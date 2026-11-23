# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# Match the other HIP consumers: compile without detecting or running a GPU.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    if(DEFINED GPU_TARGETS)
        set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}" CACHE STRING "HIP compilation targets")
    else()
        set(CMAKE_HIP_ARCHITECTURES gfx1100 CACHE STRING "HIP compilation targets")
    endif()
endif()
set(GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING "HIP package compilation targets")

project(rocwmma_type_traits_consumer LANGUAGES CXX HIP)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# The 4.0 default is off on every toolchain. Probe the STL's actual behavior,
# independently of rocWMMA's own checks, to decide whether the explicit legacy
# request can be tested. Use the same HIP compiler and flags as the consumer,
# and do not require executable linking.
include(CheckSourceCompiles)
function(check_legacy_std_traits)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_source_compiles(HIP [=[
        #include <type_traits>
        static_assert(std::is_signed<float>::value, "standard traits are available");
    ]=] ROCWMMA_STL_TRAIT_PROBE_COMPILES)
    if(NOT ROCWMMA_STL_TRAIT_PROBE_COMPILES)
        message(FATAL_ERROR "Cannot compile standard type traits; check the HIP toolchain configuration")
    endif()

    check_source_compiles(HIP [=[
        #include <type_traits>
        #if defined(__clang__)
        #if __has_warning("-Winvalid-specialization")
        // A user's -Wno-invalid-specialization must not change the expectation.
        #pragma clang diagnostic error "-Winvalid-specialization"
        #endif
        #endif
        struct trait_probe {};
        namespace std {
            template <> struct is_arithmetic<trait_probe> : true_type {};
            template <> struct is_floating_point<trait_probe> : true_type {};
            template <> struct is_signed<trait_probe> : true_type {};
        }
    ]=] ROCWMMA_STL_ACCEPTS_LEGACY_STD_TRAITS)
endfunction()
check_legacy_std_traits()

find_package(rocwmma CONFIG REQUIRED)

function(add_trait_consumer mode expected)
    # Separate object targets keep the modes in separate translation units and
    # check host/device compilation without linking or executing a test program.
    set(target rocwmma_type_traits_${mode})
    add_library(${target} OBJECT test_type_traits.hip)
    target_link_libraries(${target} PRIVATE roc::rocwmma)
    target_compile_definitions(${target} PRIVATE
        ROCWMMA_TEST_EXPECTED_LEGACY=${expected}
        ROCWMMA_SUPPRESS_LEGACY_STD_TRAIT_DEPRECATION=1
    )
    if(mode STREQUAL "default")
        target_compile_definitions(${target} PRIVATE ROCWMMA_TEST_DEFAULT_MODE=1)
    else()
        target_compile_definitions(${target} PRIVATE
            ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS=${expected}
        )
    endif()
endfunction()

add_trait_consumer(off 0)
add_trait_consumer(default 0)
if(ROCWMMA_STL_ACCEPTS_LEGACY_STD_TRAITS)
    add_trait_consumer(on 1)
    message(STATUS "Trait consumers: default=0, explicit off, explicit on")
else()
    message(STATUS "Trait consumers: default=0, explicit off; the STL forbids explicit on")
endif()
