# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25.2)

project(Origami VERSION 1.0.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(ORIGAMI_BUILD_SHARED_LIBS "Build shared libraries." ON)
option(ORIGAMI_BUILD_TESTING "Build tests." OFF)
option(ORIGAMI_ENABLE_EDIT_DELTA "Build the edit_delta scorer for GEMM kernel edits." OFF)
option(ORIGAMI_BUILD_EDIT_DELTA_CLI "Build origami-score, the JSON adapter of the edit_delta scorer (needs Python)." OFF)
option(ORIGAMI_ENABLE_FETCH "Auto-fetch dependencies with FetchContent" ON)
option(ORIGAMI_ENABLE_NN "Build NN inference stack (API, features, and weight layout)." OFF)
option(ORIGAMI_ENABLE_OLC "Build the Origami Learned Correction (OLC) re-rank (no yaml-cpp)." ON)

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    enable_testing()
endif()

set(CPACK_RESOURCE_FILE_LICENSE "${PROJECT_SOURCE_DIR}/LICENSE.md")
include(dependencies)
rocm_setup_version(VERSION ${PROJECT_VERSION})

find_package(hip REQUIRED)

if(ORIGAMI_BUILD_SHARED_LIBS)
    set(ORIGAMI_LIBRARY_TYPE SHARED)
else()
    set(ORIGAMI_LIBRARY_TYPE STATIC)
endif()
add_library(origami ${ORIGAMI_LIBRARY_TYPE})

rocm_set_soversion(origami "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")

add_library(roc::origami ALIAS origami)

set_target_properties(origami PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(origami PUBLIC cxx_std_17)

include(GenerateExportHeader)
generate_export_header(origami
    BASE_NAME ORIGAMI
    EXPORT_MACRO_NAME ORIGAMI_EXPORT
    EXPORT_FILE_NAME "${CMAKE_CURRENT_BINARY_DIR}/include/origami/origami_export.h"
    STATIC_DEFINE ORIGAMI_STATIC
)
if(NOT ORIGAMI_BUILD_SHARED_LIBS)
    target_compile_definitions(origami PUBLIC ORIGAMI_STATIC)
endif()

add_library(origami-headers INTERFACE)
add_library(roc::origami-headers ALIAS origami-headers)

target_compile_features(origami-headers INTERFACE cxx_std_17)

target_sources(origami-headers
    INTERFACE
    FILE_SET HEADERS
    BASE_DIRS
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_BINARY_DIR}/include"
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/attention.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/gemm.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/gemm_intermediates.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/hardware.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/heuristics.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/logger.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/math.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/origami.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/streamk.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/types.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/types.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/simulator/tensilelite/formocast.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/simulator/tensilelite/formocast_simulator.hpp"
        "${CMAKE_CURRENT_BINARY_DIR}/include/origami/origami_export.h"
)
target_include_directories(
    origami-headers INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(origami-headers INTERFACE hip::host)

if(ORIGAMI_BUILD_EDIT_DELTA_CLI)
    set(ORIGAMI_ENABLE_EDIT_DELTA ON)
endif()
if(ORIGAMI_ENABLE_EDIT_DELTA)
    target_sources(origami-headers INTERFACE FILE_SET HEADERS
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/edit_delta/include"
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/edit_delta/include/origami/edit_delta.hpp")
    target_sources(origami PRIVATE edit_delta/edit_delta.cpp)
endif()

# origami::nn (the model registry and backend dispatch) serves both the NN backends and OLC.
if(ORIGAMI_ENABLE_NN OR ORIGAMI_ENABLE_OLC)
    target_sources(origami-headers
        INTERFACE
        FILE_SET HEADERS
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
        FILES
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/nn.hpp"
    )
endif()

if(ORIGAMI_ENABLE_NN)
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_NN=1)
else()
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_NN=0)
endif()

if(ORIGAMI_ENABLE_OLC)
    # The other nn/olc headers (load_limits, load_validate, rank, sha256) are internal.
    target_sources(origami-headers
        INTERFACE
        FILE_SET HEADERS
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
        FILES
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/olc/library_stamp.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/olc/loaded_model.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/olc/types.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/features/gemm_olc.hpp"
    )
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_OLC=1)
else()
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_OLC=0)
endif()

set_target_properties(origami-headers PROPERTIES VERIFY_INTERFACE_HEADER_SETS ON)

target_link_libraries(origami PUBLIC roc::origami-headers)

add_dependencies(origami origami-headers_verify_interface_header_sets)

target_sources(
    origami
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/attention.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/gemm.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/gemm_intermediates.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/hardware.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/heuristics.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/logger.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/origami.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/streamk.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/types.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/tensilelite/formocast_simulator.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/tensilelite/formocast.cpp"
)

if(ORIGAMI_ENABLE_NN)
    target_sources(
        origami
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/filter.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/features/gemm_tilewright.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/twrec/b64_decode.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/twrec/load_validate.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/twrec/twrec_loader.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/twrec/rank.cpp"
    )

    # Take yaml-cpp from, in order: a target an earlier project in this build already
    # defined (rocRoller fetches its own copy), an installed package, a fetched copy.
    # Both yaml-cpp trees define the CMake target "yaml-cpp", so a second copy in one
    # build fails at configure time with "add_library cannot create target".
    if(NOT TARGET yaml-cpp::yaml-cpp)
        find_package(yaml-cpp 0.8 QUIET CONFIG)
    endif()
    if(NOT TARGET yaml-cpp::yaml-cpp)
        if(ORIGAMI_ENABLE_FETCH)
            include(FetchContent)
            # Same FetchContent name as rocRoller. Whichever project declares it first
            # wins, and the other reuses that copy instead of adding the target twice.
            FetchContent_Declare(
                yaml_cpp
                GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
                GIT_TAG yaml-cpp-0.9.0 # 56e3bb550c91fd7005566f19c079cb7a503223cf
                GIT_SHALLOW TRUE
            )
            # 0.8.0 requires CMake < 3.5, which CMake 4 rejects. 0.9.0 does not;
            # this keeps an older GIT_TAG from failing configure anyway.
            if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM
                    OR CMAKE_POLICY_VERSION_MINIMUM VERSION_LESS 3.5)
                set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
            endif()
            block(SCOPE_FOR VARIABLES)
                # yaml-cpp follows BUILD_SHARED_LIBS, which is ON for a shared origami.
                # A shared yaml-cpp would be a dependency of liborigami that is not in
                # origami-targets, and install(EXPORT) fails at generate time. Link the
                # fetched copy in statically (position independent by default) instead.
                # Set in this scope only, so it does not change other projects' yaml-cpp.
                # option() honors an existing normal variable only under CMP0077 NEW.
                set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
                set(YAML_BUILD_SHARED_LIBS OFF)
                # yaml-cpp calls include(CTest), which would create BUILD_TESTING=ON in the
                # cache and turn Origami's tests back on after ORIGAMI_BUILD_TESTING=OFF.
                # With a normal variable set, option() creates no cache entry, so a
                # BUILD_TESTING the user chose still applies after this block.
                set(BUILD_TESTING OFF)
                FetchContent_MakeAvailable(yaml_cpp)
            endblock()
        else()
            message(FATAL_ERROR "yaml-cpp not found (set ORIGAMI_ENABLE_FETCH=ON to auto-fetch)")
        endif()
    endif()
    # BUILD_INTERFACE only: a fetched yaml-cpp target is not in origami-targets.
    # Static origami (hipBLASLt sets ORIGAMI_BUILD_SHARED_LIBS=OFF) would otherwise
    # export that private link and install(EXPORT) fails at generate time.
    target_link_libraries(origami PRIVATE $<BUILD_INTERFACE:yaml-cpp::yaml-cpp>)
    # A static liborigami does not carry its dependencies, so a consumer's final link
    # needs yaml-cpp too. The exported target links the name origami_yaml_cpp, and
    # cmake/origami-yaml-deps.cmake, installed with the package config on both install
    # paths below, defines it and finds yaml-cpp. The name is used instead of
    # yaml-cpp::yaml-cpp because install(EXPORT) rejects that one when it is the fetched
    # target. A shared liborigami built with the fetched copy has yaml-cpp inside it. One built
    # against an installed shared yaml-cpp has it as a run-time dependency (see the README).
    if(NOT ORIGAMI_BUILD_SHARED_LIBS)
        target_link_libraries(origami INTERFACE $<INSTALL_INTERFACE:origami_yaml_cpp>)
        set(_origami_yaml_deps "${CMAKE_CURRENT_SOURCE_DIR}/cmake/origami-yaml-deps.cmake")
    endif()
    # A static yaml-cpp linked into a shared liborigami keeps default visibility (the
    # hidden-visibility preset covers only origami's own objects), so its YAML:: symbols
    # would be exported and could clash with rocRoller's or a distro yaml-cpp.
    get_target_property(_origami_yaml_type yaml-cpp::yaml-cpp TYPE)
    if(ORIGAMI_BUILD_SHARED_LIBS AND _origami_yaml_type STREQUAL "STATIC_LIBRARY"
            AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(origami PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
    unset(_origami_yaml_type)
endif()

if(ORIGAMI_ENABLE_NN OR ORIGAMI_ENABLE_OLC)
    target_sources(
        origami
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/model_registry.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/dispatch.cpp"
    )
endif()

# Origami Learned Correction (OLC): the ORIOLC model format, its loader and evaluator, and the
# olc_v1 re-rank backend (nn/olc).
if(ORIGAMI_ENABLE_OLC)
    target_sources(
        origami
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/olc/library_stamp.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/olc/load_validate.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/olc/orr_loader.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/olc/rank.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/olc/sha256.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/features/gemm_olc.cpp"
    )
endif()

target_link_libraries(origami PRIVATE hip::host)

if(ORIGAMI_ENABLE_OLC OR ORIGAMI_BUILD_EDIT_DELTA_CLI)
    # Stamp of the latency-model sources. An OLC model (nn/olc) carries the stamp of the
    # sources it was trained against; a load reports whether this build's differ (provenance,
    # not a check). The nn/ backends, OLC included, are excluded so the stamp tracks only the
    # model the corrections were trained against. origami-score reports the stamp as
    # origami_source_hash.
    file(GLOB_RECURSE _origami_stamp_files
         RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
         CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/*.hpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/*.cpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/*.hpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/*.cpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/*.hpp")
    list(FILTER _origami_stamp_files EXCLUDE REGEX "^include/origami/nn/")
    list(SORT _origami_stamp_files)
    set(_origami_stamp_lines "")
    foreach(_f IN LISTS _origami_stamp_files)
        file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${_f}" _h)
        string(APPEND _origami_stamp_lines "${_f}\t${_h}\n")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${_f}")
    endforeach()
    string(SHA256 _origami_source_hash "${_origami_stamp_lines}")
    set(ORIGAMI_SOURCE_HASH "sha256:${_origami_source_hash}")
    set(ORIGAMI_SOURCE_COMMIT "unknown")
    if(GIT_EXECUTABLE)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" --no-optional-locks log -1 --format=%H --
                    include/origami src/origami src/simulator ":(exclude)include/origami/nn"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE _origami_source_commit
            RESULT_VARIABLE _origami_git_result
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_origami_git_result EQUAL 0 AND _origami_source_commit MATCHES "^[0-9a-f]+$")
            set(ORIGAMI_SOURCE_COMMIT "${_origami_source_commit}")
        endif()
    endif()
    message(STATUS "Origami source stamp: ${ORIGAMI_SOURCE_HASH} (commit ${ORIGAMI_SOURCE_COMMIT})")
    file(CONFIGURE
         OUTPUT "${PROJECT_BINARY_DIR}/src/origami_source_stamp.hpp"
         CONTENT "#pragma once\n#define ORIGAMI_SOURCE_HASH \"@ORIGAMI_SOURCE_HASH@\"\n#define ORIGAMI_SOURCE_COMMIT \"@ORIGAMI_SOURCE_COMMIT@\"\n"
         @ONLY)
    target_include_directories(origami PRIVATE "${PROJECT_BINARY_DIR}/src")
endif()

# Windows VERSIONINFO for the shipped origami DLL and test binary. Each binary is stamped where it
# is created, and the check at the end of this file fails configure, on every platform, if a DLL/EXE
# target here has no version resource. The sparse checkout for the Python install in README.md
# includes the shared module; checkouts without it, such as an sdist, skip version resources.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/modules/rocm_libraries_version_resource.cmake"
        OPTIONAL RESULT_VARIABLE _origami_version_resource_module)
if(NOT _origami_version_resource_module AND WIN32)
    message(WARNING "Origami: cmake/modules/rocm_libraries_version_resource.cmake is not in this checkout; "
                    "origami.dll will be built without a version resource. Add cmake/modules to a sparse "
                    "checkout to embed it.")
endif()
set(ORIGAMI_VERSION_COMMIT_ID "unknown")
if(WIN32 AND GIT)
    execute_process(
        COMMAND "${GIT}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE _origami_git_commit_id
        RESULT_VARIABLE _origami_git_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_origami_git_result EQUAL 0 AND _origami_git_commit_id)
        set(ORIGAMI_VERSION_COMMIT_ID "${_origami_git_commit_id}")
    endif()
endif()

# Stamp TARGET with origami's version resource. Does nothing without the shared module, or for a
# static library, which has no PE image of its own.
function(origami_add_version_resource TARGET DESCRIPTION)
    get_target_property(type ${TARGET} TYPE)
    if(NOT _origami_version_resource_module OR type STREQUAL "STATIC_LIBRARY")
        return()
    endif()
    rocm_libraries_add_version_resource(${TARGET} "${TARGET}" "${DESCRIPTION}"
        VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
        PRODUCT_NAME "AMD ROCm Origami ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR} (${PROJECT_VERSION_TWEAK})"
        COMMENTS "Git commit: ${ORIGAMI_VERSION_COMMIT_ID}")
endfunction()

origami_add_version_resource(origami
    "AMD Origami - Analytical GEMM Kernel Configuration Selection Library for GPU Computing")

if(ORIGAMI_BUILD_EDIT_DELTA_CLI)
    include(edit_delta/cli.cmake)
endif()

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(ORIGAMI_INSTALL_COMPONENT)
    rocm_install(TARGETS origami COMPONENT "${ORIGAMI_INSTALL_COMPONENT}")

    install(TARGETS origami-headers
        EXPORT origami-targets
        FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )

    set(_origami_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/origami")
    install(EXPORT origami-targets
        NAMESPACE roc::
        DESTINATION "${_origami_config_dir}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )

    if(_origami_yaml_deps)
        # origami-config.cmake includes it when present.
        install(FILES "${_origami_yaml_deps}"
            DESTINATION "${_origami_config_dir}"
            COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
        )
    endif()

    include(CMakePackageConfigHelpers)
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/origami-config.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config.cmake"
        INSTALL_DESTINATION "${_origami_config_dir}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config-version.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config-version.cmake"
        DESTINATION "${_origami_config_dir}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )
    unset(_origami_config_dir)
else()
    rocm_install(TARGETS origami)

    install(TARGETS origami-headers
        EXPORT origami-targets
        FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        COMPONENT devel
    )

    # rocm_export_targets() writes its own config file, not origami-config.cmake.in. Its
    # INCLUDE files are installed beside it and included before the targets file.
    set(_origami_export_include)
    if(_origami_yaml_deps)
        set(_origami_export_include INCLUDE "${_origami_yaml_deps}")
    endif()

    rocm_export_targets(
        TARGETS
        roc::origami
        roc::origami-headers
        DEPENDS
        PACKAGE
        hip
        ${_origami_export_include}
        NAMESPACE
        roc::
    )
    unset(_origami_export_include)
endif()
unset(_origami_yaml_deps)

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    rocm_install(TARGETS origami-tests COMPONENT tests)
endif()

# Every DLL/EXE target defined here needs origami_add_version_resource where it is created. The
# Python extension is excluded because it installs as a Python package, not to bin/.
if(_origami_version_resource_module)
    rocm_libraries_check_version_resources(
        DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        EXCLUDE _pyorigami)
endif()
