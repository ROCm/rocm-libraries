# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25.2)

project(Origami VERSION 2.0.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(dependencies)

rocm_setup_version(VERSION ${PROJECT_VERSION})

option(ORIGAMI_BUILD_SHARED_LIBS "Build Origami libraries as shared vs static." ON)
option(ORIGAMI_ENABLE_PYTHON "Enable Python bindings." OFF)
option(ORIGAMI_BUILD_TESTING "Build tests." OFF)
option(ORIGAMI_ENABLE_FETCH "Auto-fetch dependencies with FetchContent" ON)
option(ORIGAMI_ENABLE_NN "Build NN inference stack (API, features, and weight layout)." OFF)

find_package(hip REQUIRED)

# Configure the Windows version resource (PE VERSIONINFO) embedded into
# origami.dll. This mirrors the sibling rocBLAS/hipBLAS/hipBLASLt libraries so
# the DLL reports file/product version metadata in its Windows file
# properties. A resource compiler is required to compile version.rc; the
# ROCm toolchain detects one (llvm-rc/rc) or sets CMAKE_RC_COMPILER to a
# NOTREQUIRED/NOTFOUND sentinel when none is available. When no real
# compiler is present, warn and skip the resource rather than fail
# configuration, so the DLL still builds (without version metadata) on
# machines lacking a resource compiler.
if(WIN32 AND CMAKE_RC_COMPILER AND NOT CMAKE_RC_COMPILER MATCHES "NOTREQUIRED|NOTFOUND")
    set(ORIGAMI_VERSION_COMMIT_ID "unknown")
    if(GIT_EXECUTABLE)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE _origami_git_commit_id
            RESULT_VARIABLE _origami_git_result
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_origami_git_result EQUAL 0 AND _origami_git_commit_id)
            set(ORIGAMI_VERSION_COMMIT_ID "${_origami_git_commit_id}")
        endif()
    endif()
    string(TIMESTAMP ORIGAMI_COPYRIGHT_YEAR "%Y")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/version.rc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/version.rc"
        @ONLY)
    set(_origami_have_version_rc TRUE)
elseif(WIN32)
    message(WARNING
        "Origami: no Windows resource compiler (llvm-rc/rc) detected; "
        "origami.dll will be built WITHOUT VERSIONINFO metadata. Install "
        "the Windows SDK or make llvm-rc available (e.g. on PATH or in "
        "the ROCm llvm/bin directory) to embed version info.")
endif()

set(BUILD_SHARED_LIBS "${ORIGAMI_BUILD_SHARED_LIBS}")
add_library(origami)
if(WIN32 AND BUILD_SHARED_LIBS AND _origami_have_version_rc)
    target_sources(origami PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/version.rc")
endif()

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
    EXPORT_FILE_NAME "${PROJECT_BINARY_DIR}/include/origami/origami_export.h"
    STATIC_DEFINE ORIGAMI_STATIC
)
if(NOT BUILD_SHARED_LIBS)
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
        "${PROJECT_BINARY_DIR}/include"
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/attention.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/gemm.hpp"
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
        "${PROJECT_BINARY_DIR}/include/origami/origami_export.h"
)
target_include_directories(
    origami-headers INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(origami-headers INTERFACE hip::host)

if(ORIGAMI_ENABLE_NN)
    target_sources(origami-headers
        INTERFACE
        FILE_SET HEADERS
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
        FILES
            "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/nn/nn.hpp"
    )
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_NN=1)
else()
    target_compile_definitions(origami-headers INTERFACE ORIGAMI_ENABLE_NN=0)
endif()

set_target_properties(origami-headers PROPERTIES VERIFY_INTERFACE_HEADER_SETS ON)

target_link_libraries(origami PUBLIC roc::origami-headers)

add_dependencies(origami origami-headers_verify_interface_header_sets)

target_sources(
    origami
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/attention.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/gemm.cpp"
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
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/model_registry.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/dispatch.cpp"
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
    if(NOT BUILD_SHARED_LIBS)
        target_link_libraries(origami INTERFACE $<INSTALL_INTERFACE:origami_yaml_cpp>)
        set(_origami_yaml_deps "${CMAKE_CURRENT_SOURCE_DIR}/cmake/origami-yaml-deps.cmake")
    endif()
    # A static yaml-cpp linked into a shared liborigami keeps default visibility (the
    # hidden-visibility preset covers only origami's own objects), so its YAML:: symbols
    # would be exported and could clash with rocRoller's or a distro yaml-cpp.
    get_target_property(_origami_yaml_type yaml-cpp::yaml-cpp TYPE)
    if(BUILD_SHARED_LIBS AND _origami_yaml_type STREQUAL "STATIC_LIBRARY"
            AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(origami PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
    unset(_origami_yaml_type)
endif()

target_link_libraries(origami PRIVATE hip::host)

if(ORIGAMI_ENABLE_PYTHON)
    add_subdirectory(python)
endif()

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    enable_testing()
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
