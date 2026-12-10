# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.25.2)
    set(TENSILELITE_STANDALONE ON)
    cmake_path(SET ROCM_LIBRARIES_ROOT NORMALIZE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    include("${ROCM_LIBRARIES_ROOT}/cmake/modules/default_amdclang.cmake")
else()
    set(TENSILELITE_STANDALONE OFF)
endif()

set(TENSILELITE_PROJECT_VERSION "1.5.0" CACHE STRING "Semantic version string.")
project(tensilelite VERSION "${TENSILELITE_PROJECT_VERSION}" LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakeDependentOption)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(TENSILELITE_STANDALONE)
    list(APPEND CMAKE_MODULE_PATH "${ROCM_LIBRARIES_ROOT}/cmake/modules")
    include(fetch_rocm_cmake)

    if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
        if(WIN32)
            set(CMAKE_INSTALL_PREFIX "C:/hipSDK" CACHE PATH "Install path prefix." FORCE)
        else()
            set(CMAKE_INSTALL_PREFIX "/opt/rocm" CACHE PATH "Install path prefix." FORCE)
        endif()
    endif()

    set(TENSILELITE_RUNTIME_COMPONENT runtime)
    set(TENSILELITE_DEVEL_COMPONENT devel)
else()
    set(TENSILELITE_RUNTIME_COMPONENT tensilelite)
    set(TENSILELITE_DEVEL_COMPONENT tensilelite-devel)
endif()

# project() clears PROJECT_VERSION_TWEAK when the semantic version has no fourth component.
# rocm-cmake uses this value as the package release, so restore the source commit tag.
rocm_get_git_commit_tag(PROJECT_VERSION_TWEAK)

option(TENSILELITE_ENABLE_HOST "Build the TensileLite host library." ON)
option(TENSILELITE_BUILD_SHARED_LIBS "Build the TensileLite host library as shared vs static." ON)
option(TENSILELITE_ENABLE_YAML "Use YAML for parsing configuration files." OFF)
cmake_dependent_option(TENSILELITE_ENABLE_MXDATAGENERATOR
    "Use mxDataGenerator for pre-swizzled MX scale strides." ON "NOT WIN32" OFF)
set(BUILD_SHARED_LIBS "${TENSILELITE_BUILD_SHARED_LIBS}")

if(TENSILELITE_STANDALONE)
    if(TENSILELITE_ENABLE_CLIENT OR TENSILELITE_BUILD_TESTING OR BUILD_TESTING)
        message(FATAL_ERROR "The TensileLite client and tests require the hipBLASLt build.")
    endif()

    find_package(hip REQUIRED)
    find_package(origami CONFIG REQUIRED)
    if(TENSILELITE_ENABLE_MXDATAGENERATOR)
        find_package(mxDataGenerator CONFIG REQUIRED)
    endif()
endif()

if(NOT TENSILELITE_ENABLE_YAML)
    find_package(msgpack-cxx CONFIG)
    if(msgpack-cxx_FOUND)
        message(STATUS "Found msgpack-cxx (>=6.x)")
        set(tensilelite_msgpack_target "msgpack-cxx")
    else()
        find_package(msgpackc-cxx CONFIG REQUIRED NAMES msgpackc-cxx msgpack)
        set(tensilelite_msgpack_target "msgpackc-cxx")
        message(STATUS "Found msgpack (<=5.x)")
    endif()
endif()

if(TENSILELITE_ENABLE_YAML AND TENSILELITE_STANDALONE)
    find_package(LLVM REQUIRED)
endif()

if(TENSILELITE_ENABLE_MXDATAGENERATOR AND NOT TARGET roc::mxDataGeneratorPreSwizzle)
    message(FATAL_ERROR "TENSILELITE_ENABLE_MXDATAGENERATOR requires roc::mxDataGeneratorPreSwizzle")
endif()

option(TENSILELITE_ENABLE_HOST_ASAN "Enable AddressSanitizer for host code" OFF)
option(TENSILELITE_ENABLE_HOST_TSAN "Enable ThreadSanitizer for host code" OFF)
option(TENSILELITE_ENABLE_COVERAGE "Enable code coverage instrumentation" OFF)
mark_as_advanced(TENSILELITE_ENABLE_HOST_ASAN)
mark_as_advanced(TENSILELITE_ENABLE_HOST_TSAN)
mark_as_advanced(TENSILELITE_ENABLE_COVERAGE)

if(TENSILELITE_ENABLE_HOST_ASAN AND TENSILELITE_ENABLE_HOST_TSAN)
    message(FATAL_ERROR "ASAN and TSAN cannot be enabled simultaneously")
endif()

# One list of the host sources the MessagePack writer needs. tensilelite-host
# compiles them, and the no-host / YAML writer links the same list.
set(TENSILELITE_HOST_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/Activation.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/AMDGPU.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/ContractionProblem.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/ContractionSolution.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/DataTypes.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Debug.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/EmbeddedData.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/EmbeddedLibrary.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/KernelArguments.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/KernelLanguageTypes.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/MLFeatures.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/MLPNet.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/OrigamiOLC.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/PerformanceMetricTypes.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/ScalarValueTypes.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/StreamK.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/TensorDescriptor.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/TensorOps.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Tensile.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Utils.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/hip/HipHardware.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/hip/HipSolutionAdapter.cpp"
)
set(TENSILELITE_HOST_MSGPACK_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/msgpack/MessagePack.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/msgpack/SolutionState.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/msgpack/Writing.cpp"
)

add_subdirectory(rocisa)
if(COMMAND hipblaslt_install_generator_support)
    hipblaslt_install_generator_support()
endif()

if(TENSILELITE_ENABLE_HOST)
    find_package(ZLIB REQUIRED)

    add_library(tensilelite-host)
    add_library(roc::tensilelite-host ALIAS tensilelite-host)

    set_target_properties(tensilelite-host
        PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
    )
    rocm_set_soversion(tensilelite-host "1.0")

    if(BUILD_SHARED_LIBS AND NOT WIN32)
        target_link_options(tensilelite-host PRIVATE "LINKER:--exclude-libs,ALL")
    endif()

    target_compile_features(tensilelite-host PUBLIC cxx_std_20)

    include(GenerateExportHeader)
    generate_export_header(tensilelite-host
        BASE_NAME TENSILELITEHOST
        EXPORT_MACRO_NAME TENSILELITEHOST_EXPORT
        EXPORT_FILE_NAME "${CMAKE_CURRENT_BINARY_DIR}/include/tensilelitehost/export.h"
    )
    target_compile_definitions(tensilelite-host
        PUBLIC
            $<BUILD_INTERFACE:__HIP_HCC_COMPAT_MODE__=1> # if we don't have this we fail tests on 942_304cu
    )

    # PUBLIC because it changes the layout of MasterSolutionLibrary: every target
    # that includes the TensileLite headers has to agree on it.
    if(HIPBLASLT_ENABLE_LOCAL_KERNELS)
        target_compile_definitions(tensilelite-host PUBLIC TENSILELITE_ENABLE_LOCAL_KERNELS)
    endif()

    if(TENSILELITE_ENABLE_HOST_ASAN)
        # Apply sanitizer only to host code, not device code
        # Use SHELL: to pass flags that should not be applied to device offload
        target_compile_options(tensilelite-host PUBLIC
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fsanitize=address>>
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fno-omit-frame-pointer>>
        )
        target_link_options(tensilelite-host PUBLIC
            $<BUILD_INTERFACE:SHELL:-Xarch_host -fsanitize=address>
        )
    endif()

    if(TENSILELITE_ENABLE_HOST_TSAN)
        # Apply sanitizer only to host code, not device code
        # Use SHELL: to pass flags that should not be applied to device offload
        target_compile_options(tensilelite-host PUBLIC
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fsanitize=thread>>
        )
        target_link_options(tensilelite-host PUBLIC
            $<BUILD_INTERFACE:SHELL:-Xarch_host -fsanitize=thread>
        )
    endif()

    if(TENSILELITE_ENABLE_YAML)
        target_link_libraries(tensilelite-host PRIVATE LLVMObjectYAML)
        target_include_directories(tensilelite-host PRIVATE ${LLVM_INCLUDE_DIRS})
        target_compile_definitions(tensilelite-host PUBLIC $<BUILD_INTERFACE:TENSILE_YAML>)
    else()
        target_link_libraries(tensilelite-host PRIVATE ${tensilelite_msgpack_target})
        target_compile_definitions(tensilelite-host PUBLIC $<BUILD_INTERFACE:TENSILE_MSGPACK>)
    endif()

    target_include_directories(tensilelite-host
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )

    target_link_libraries(tensilelite-host
        PUBLIC
            $<BUILD_INTERFACE:rocisa::rocisa-cpp>
            roc::origami
            $<BUILD_INTERFACE:hip::host>
        PRIVATE
            hip::device
            ZLIB::ZLIB
    )

    if(HIPBLASLT_ENABLE_TILEWRIGHT AND TARGET roc::tilewright)
        # tilewright is not installed with TensileLite, so an installed static
        # TensileLite could not satisfy its references for downstream links.
        if(NOT BUILD_SHARED_LIBS AND NOT CMAKE_SKIP_INSTALL_RULES)
            message(STATUS "tensilelite-host: built without tilewright (an installed static TensileLite cannot carry it)")
        else()
            target_link_libraries(tensilelite-host PUBLIC $<BUILD_INTERFACE:roc::tilewright>)
            target_compile_definitions(tensilelite-host PUBLIC $<BUILD_INTERFACE:TENSILELITE_HAS_TILEWRIGHT>)
            set_property(GLOBAL PROPERTY TENSILELITE_HAS_TILEWRIGHT TRUE)
        endif()
    endif()

    # The code a solution selection runs, placed together in the shared host
    # library: every function of it, of tilewright and of origami in a section
    # of its own, and the functions cmake/host_selection_order.txt lists first
    # (lld's --symbol-ordering-file). A selection whose code is not cached then
    # misses fewer pages and lines of code. Only where the linker takes the
    # option; elsewhere the layout stays the default one. The linker check is
    # cached: after switching linkers in a build directory, clear
    # TENSILELITE_LINKER_ORDERS_SYMBOLS from the cache. A source path that
    # holds a comma keeps the default layout, since the linker option would be
    # split there.
    option(TENSILELITE_ORDER_SELECTION_CODE
        "Place the host library's selection code together (linkers with --symbol-ordering-file)." ON)
    set(_tensilelite_order "${CMAKE_CURRENT_SOURCE_DIR}/cmake/host_selection_order.txt")
    if(TENSILELITE_ORDER_SELECTION_CODE AND BUILD_SHARED_LIBS AND NOT WIN32
       AND NOT _tensilelite_order MATCHES ",")
        include(CheckLinkerFlag)
        check_linker_flag(CXX "LINKER:--symbol-ordering-file=${_tensilelite_order}"
            TENSILELITE_LINKER_ORDERS_SYMBOLS)
        if(TENSILELITE_LINKER_ORDERS_SYMBOLS)
            target_compile_options(tensilelite-host PRIVATE -ffunction-sections)
            foreach(_tensilelite_ordered roc::tilewright roc::origami)
                if(NOT TARGET ${_tensilelite_ordered})
                    continue()
                endif()
                get_target_property(_tensilelite_target ${_tensilelite_ordered} ALIASED_TARGET)
                if(NOT _tensilelite_target)
                    set(_tensilelite_target ${_tensilelite_ordered})
                endif()
                get_target_property(_tensilelite_imported ${_tensilelite_target} IMPORTED)
                if(NOT _tensilelite_imported)
                    target_compile_options(${_tensilelite_target} PRIVATE -ffunction-sections)
                endif()
            endforeach()
            target_link_options(tensilelite-host
                PRIVATE
                    "LINKER:--symbol-ordering-file=${_tensilelite_order}"
                    "LINKER:--no-warn-symbol-ordering"
            )
            set_property(TARGET tensilelite-host APPEND PROPERTY LINK_DEPENDS "${_tensilelite_order}")
            # Read by the test that checks that every listed function exists.
            set_property(TARGET tensilelite-host PROPERTY TENSILELITE_SELECTION_ORDER "${_tensilelite_order}")
        endif()
    endif()

    if(TENSILELITE_ENABLE_MXDATAGENERATOR)
        target_link_libraries(tensilelite-host
            PRIVATE $<BUILD_INTERFACE:roc::mxDataGeneratorPreSwizzle>)
        target_compile_definitions(tensilelite-host PRIVATE HIPBLASLT_ENABLE_MXDATAGENERATOR)
    endif()

    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES ${HIP_INCLUDE_DIRS})
    set(CMAKE_REQUIRED_LIBRARIES hip::device)
    check_cxx_source_compiles("
        #include <hip/hip_runtime.h>
        int main() {
            hipLaunchAttributeID id = hipLaunchAttributeClusterDimension;
            return 0;
        }
    " HIP_HAS_CLUSTER_LAUNCH)
    if(HIP_HAS_CLUSTER_LAUNCH)
        target_compile_definitions(tensilelite-host PRIVATE HIP_HAS_CLUSTER_LAUNCH)
    endif()

    if(TENSILELITE_ENABLE_COVERAGE)
        message(STATUS "Enabling C++ code coverage instrumentation for tensilelite-host")
        target_compile_options(tensilelite-host PRIVATE -fprofile-instr-generate -fcoverage-mapping)
        target_link_options(tensilelite-host PUBLIC $<BUILD_INTERFACE:-fprofile-instr-generate -fcoverage-mapping>)
    endif()

    add_subdirectory(src)
    add_subdirectory(include)

    install(TARGETS tensilelite-host
        EXPORT tensilelite-targets
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT ${TENSILELITE_RUNTIME_COMPONENT}
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT ${TENSILELITE_RUNTIME_COMPONENT}
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
        FILE_SET tensilelite_public_headers
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
        FILE_SET tensilelite_generated_headers
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
        FILE_SET rocisa_public_headers
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
    )

    set(_tensilelite_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/tensilelite")
    install(EXPORT tensilelite-targets
        NAMESPACE roc::
        DESTINATION "${_tensilelite_config_dir}"
        COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
    )

    include(CMakePackageConfigHelpers)
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tensilelite-config.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/tensilelite-config.cmake"
        INSTALL_DESTINATION "${_tensilelite_config_dir}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/tensilelite-config-version.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(
        FILES
            "${CMAKE_CURRENT_BINARY_DIR}/tensilelite-config.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/tensilelite-config-version.cmake"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hipblaslt_codegen.cmake"
        DESTINATION "${_tensilelite_config_dir}"
        COMPONENT ${TENSILELITE_DEVEL_COMPONENT}
    )
    unset(_tensilelite_config_dir)

    if(TENSILELITE_BUILD_SHARED_LIBS AND NOT WIN32)
        set_property(TARGET tensilelite-host PROPERTY
            INSTALL_RPATH "$ORIGIN;$ORIGIN/../llvm/lib")
    endif()

    # Build-time check of the OLC models against the kernel library just built
    # (device-library/CMakeLists.txt runs it per arch).
    if(ORIGAMI_ENABLE_OLC)
        add_executable(origami-olc-library-check
            "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/origami_olc_library_check.cpp")
        target_link_libraries(origami-olc-library-check PRIVATE tensilelite-host)
    endif()

    if(TENSILELITE_ENABLE_CLIENT)
        add_subdirectory(client)
    endif()

    if(NOT TENSILELITE_STANDALONE AND (TENSILELITE_BUILD_TESTING OR BUILD_TESTING))
        add_subdirectory(tests)
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/tensilelite_packaging.cmake")
