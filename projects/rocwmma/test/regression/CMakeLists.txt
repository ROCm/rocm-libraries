###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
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
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 # SOFTWARE.
 #
 ###############################################################################

# Regression test category - simplified test infrastructure for bug reproducers
#
# Key differences from other test categories:
# - Single executable containing all regression tests
# - Uses standard GTest::gtest_main (not rocwmma_gtest_main.cpp)
# - No emulation framework (no smoke/regression/extended variants)
# - Validation-only (no benchmark mode)
# - Minimal boilerplate per test
# - Flat directory structure (no subdirectories)
#
# Adding a new test: Add a new <name>.cpp file in this directory and rebuild (no CMake changes needed).
#                    Recommended naming convention: issue_<number>.cpp (for example, issue_4398.cpp).

# Collect all regression test source files
file(GLOB REGRESSION_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# Keep the macro configuration isolated, and allow host/hipRTC checks to run
# without hip_device.cpp's static GPU guard.
list(REMOVE_ITEM REGRESSION_TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/hip_no_half_conversions.cpp")
add_executable(rocwmma_half_conversion_tests hip_no_half_conversions.cpp)
target_link_libraries(rocwmma_half_conversion_tests PRIVATE
                     rocwmma GTest::gtest GTest::gtest_main hiprtc::hiprtc ${ROCWMMA_OPENMP_LIBRARY})
target_include_directories(rocwmma_half_conversion_tests PRIVATE ${ROCWMMA_TEST_INCLUDE_DIRS})
target_compile_definitions(rocwmma_half_conversion_tests PRIVATE
                          __HIP_NO_HALF_CONVERSIONS__=1 __HIP_NO_HALF_OPERATORS__=1)
add_test(NAME regression_half_conversions COMMAND rocwmma_half_conversion_tests)
# Build-tree hipRTC tests must compile this checkout's headers.
set_property(TEST regression_half_conversions PROPERTY ENVIRONMENT
             "ROCWMMA_INCLUDE_PATH=${PROJECT_SOURCE_DIR}/library/include")

# Only build if we have test files
if(REGRESSION_TEST_SOURCES)
    # Create single executable from all test sources
    set(TEST_TARGET rocwmma_regression_tests)

    add_executable(${TEST_TARGET}
        ${REGRESSION_TEST_SOURCES}
        ${CMAKE_CURRENT_SOURCE_DIR}/../hip_device.cpp)
    add_dependencies(${TEST_TARGET} rocwmma_half_conversion_tests)

    # Link against rocWMMA and GTest
    target_link_libraries(${TEST_TARGET} rocwmma GTest::gtest GTest::gtest_main hiprtc::hiprtc)
    target_link_libraries(${TEST_TARGET} ${ROCWMMA_OPENMP_LIBRARY})
    if(UNIX)
        set_target_properties(${TEST_TARGET} PROPERTIES INSTALL_RPATH "\$ORIGIN/../llvm/lib")
        target_link_libraries(${TEST_TARGET} "-fno-rtlib-add-rpath")
    endif()

    # Include directories
    target_include_directories(${TEST_TARGET} PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}
                               ${ROCWMMA_TEST_INCLUDE_DIRS})

    # Use offload compress flag if supported
    if(BUILD_OFFLOAD_COMPRESS AND CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
        target_compile_options(${TEST_TARGET} PRIVATE "--offload-compress")
    endif()

    # Add validation tests definition
    target_compile_definitions(${TEST_TARGET} PRIVATE ROCWMMA_VALIDATION_TESTS)

    # hipRTC tests compile against the headers under test. When the binary runs
    # from its build directory, those are the source headers; an installed
    # binary uses <prefix>/include instead (see reg_common.hpp).
    target_compile_definitions(${TEST_TARGET} PRIVATE
        ROCWMMA_TEST_BUILD_DIR="$<TARGET_FILE_DIR:${TEST_TARGET}>"
        ROCWMMA_TEST_SOURCE_INCLUDE_DIR="${PROJECT_SOURCE_DIR}/library/include")

    # hip_no_half.cpp checks that rocWMMA builds with HIP_NO_HALF.
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/hip_no_half.cpp
                                PROPERTIES COMPILE_DEFINITIONS HIP_NO_HALF)

    # coop_device_asserts.cpp runs the opt-in ROCWMMA_DEVICE_ASSERTS checks. They use
    # assert, so NDEBUG, which Release builds define, must be undefined as well.
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/coop_device_asserts.cpp
                                PROPERTIES COMPILE_DEFINITIONS ROCWMMA_DEVICE_ASSERTS=1
                                           COMPILE_OPTIONS -UNDEBUG)

    # Add support to build the target's assembly files
    if(ROCWMMA_BUILD_ASSEMBLY)
        foreach(file_name ${REGRESSION_TEST_SOURCES})
            # Replicate the current source tree in the build output/assembly folder
            file(RELATIVE_PATH relative_file_path "${CMAKE_CURRENT_SOURCE_DIR}" "${file_name}")
            string(REPLACE "../" "__/" relative_file_string "${relative_file_path}")
            add_custom_command(TARGET ${TEST_TARGET}
                               POST_BUILD
                               COMMAND make ARGS ${relative_file_string}.s
                               COMMAND ${CMAKE_COMMAND} -E copy
                                 "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/${TEST_TARGET}.dir/${relative_file_string}.s"
                                 "${CMAKE_CURRENT_BINARY_DIR}/assembly/${relative_file_string}.s"
                               WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        endforeach()
    endif()

    # Keep the complete regression suite, including every gfx1251 case, except
    # the LargeLdm cases: each allocates up to ~4.5 GB, so they run in the separate
    # regression_large_ldm entry, which is not in the quick test tiers.
    set(LARGE_LDM_FILTER "*LargeLdm.*")
    add_test(NAME regression_tests COMMAND ${TEST_TARGET} --gtest_filter=-${LARGE_LDM_FILTER})
    set_property(TEST regression_tests PROPERTY SKIP_REGULAR_EXPRESSION "no ROCm-capable device" "unsupported host device")

    add_test(NAME regression_large_ldm COMMAND ${TEST_TARGET} --gtest_filter=${LARGE_LDM_FILTER})
    set_property(TEST regression_large_ldm PROPERTY SKIP_REGULAR_EXPRESSION "no ROCm-capable device" "unsupported host device")

    # Run the gfx1251 cases independently as well: a simulator abort in another
    # regression must not prevent this coverage from running and being reported.
    add_test(NAME regression_gfx1251_wmma COMMAND ${TEST_TARGET} --gtest_filter=WmmaGfx1251.*)
    set_property(TEST regression_gfx1251_wmma PROPERTY SKIP_REGULAR_EXPRESSION
                 "no ROCm-capable device" "unsupported host device" "requires gfx1251")

    # Install the executable
    rocm_install_targets(
        TARGETS ${TEST_TARGET} rocwmma_half_conversion_tests
        COMPONENT tests
    )

    # Add to install test file
    get_target_property(EXE_NAME ${TEST_TARGET} RUNTIME_OUTPUT_NAME)
    if(EXE_NAME STREQUAL "EXE_NAME-NOTFOUND")
        get_target_property(EXE_NAME ${TEST_TARGET} OUTPUT_NAME)
        if(EXE_NAME STREQUAL "EXE_NAME-NOTFOUND")
            set(EXE_NAME "${TEST_TARGET}")
        endif()
    endif()

    file(APPEND "${INSTALL_TEST_FILE}" "add_test(regression_tests \"../${EXE_NAME}\" --gtest_filter=-${LARGE_LDM_FILTER})\n")
    file(APPEND "${INSTALL_TEST_FILE}" "set_tests_properties(regression_tests PROPERTIES SKIP_REGULAR_EXPRESSION \"no ROCm-capable device;unsupported host device\")\n")

    # Only in the main install tree, so it is labelled standard and above, not quick.
    file(APPEND "${INSTALL_TEST_FILE}" "add_test(regression_large_ldm \"../${EXE_NAME}\" --gtest_filter=${LARGE_LDM_FILTER})\n")
    file(APPEND "${INSTALL_TEST_FILE}" "set_tests_properties(regression_large_ldm PROPERTIES SKIP_REGULAR_EXPRESSION \"no ROCm-capable device;unsupported host device\")\n")

  file(APPEND "${INSTALL_SMOKE_TEST_FILE}" "add_test(\"regression_tests\" \"../../${EXE_NAME}\" --gtest_filter=-${LARGE_LDM_FILTER})\n")
  file(APPEND "${INSTALL_SMOKE_TEST_FILE}" "set_tests_properties(\"regression_tests\" PROPERTIES SKIP_REGULAR_EXPRESSION \"no ROCm-capable device;unsupported host device\")\n")

  file(APPEND "${INSTALL_REGRESSION_TEST_FILE}" "add_test(\"regression_tests\" \"../../${EXE_NAME}\" --gtest_filter=-${LARGE_LDM_FILTER})\n")
  file(APPEND "${INSTALL_REGRESSION_TEST_FILE}" "set_tests_properties(\"regression_tests\" PROPERTIES SKIP_REGULAR_EXPRESSION \"no ROCm-capable device;unsupported host device\")\n")

    # Installed tests run in their CTest file's directory; keep their headers relocatable.
    file(RELATIVE_PATH TEST_INCLUDE_DIR "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
    foreach(TEST_FILE IN ITEMS "${INSTALL_TEST_FILE}" "${INSTALL_SMOKE_TEST_FILE}" "${INSTALL_REGRESSION_TEST_FILE}")
        if("${TEST_FILE}" STREQUAL "${INSTALL_TEST_FILE}")
            set(TEST_EXE "../${EXE_NAME}")
        else()
            set(TEST_EXE "../../${EXE_NAME}")
        endif()
        file(APPEND "${TEST_FILE}" "add_test(regression_gfx1251_wmma \"${TEST_EXE}\" --gtest_filter=WmmaGfx1251.*)\n")
        file(APPEND "${TEST_FILE}" "set_tests_properties(regression_gfx1251_wmma PROPERTIES SKIP_REGULAR_EXPRESSION \"no ROCm-capable device;unsupported host device;requires gfx1251\")\n")
        get_filename_component(TEST_BIN_DIR "${TEST_EXE}" DIRECTORY)
        file(APPEND "${TEST_FILE}" "add_test(regression_half_conversions \"${TEST_BIN_DIR}/rocwmma_half_conversion_tests\")\n")
        file(APPEND "${TEST_FILE}" "set_tests_properties(regression_half_conversions PROPERTIES ENVIRONMENT \"ROCWMMA_INCLUDE_PATH=${TEST_BIN_DIR}/${TEST_INCLUDE_DIR}\")\n")
    endforeach()

    message(STATUS "Regression tests: Enabled (${TEST_TARGET})")
else()
    message(STATUS "Regression tests: No test files found in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()
