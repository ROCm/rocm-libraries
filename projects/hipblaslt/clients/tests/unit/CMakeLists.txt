# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Host-only client unit tests, compiled into both hipblaslt-test and the
# standalone hipblaslt-test-hostunit binary below. See README.md for why, for
# the *HostUnit* selection wiring, and for how to add a new test here.
set(HIPBLASLT_HOST_UNIT_TEST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/alpha_mode_logging_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/adaptive_sm_count_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/allclose_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/arch_name_cache_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/arguments_init_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bench_options_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bench_verify_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_reporting_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cblas_reference_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/client_process_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/client_reporting_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exception_logging_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/grouped_predicate_problem_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/matmul_desc_attribute_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mx_integer_exact_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mx_scale_format_predicate_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mx_scale_setup_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mx_tile128x4_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/parser_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rocroller_kernel_match_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rocroller_kernel_select_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rocroller_streamk_status_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/scaling_format_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxdatagen_maf1_0_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxdatagen_maf2_0_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxdatagen_k_along_columns_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxdatagen_padded_ld_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/solution_index_case_gtest.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/yaml_conversion_gtest.cpp
)

# The unbuildable-configuration lookup is compiled in from the library, so its
# table is tested on a machine without a GPU. Only these two sources see the
# rocRoller ranker's headers and the table.
set(HIPBLASLT_ROCROLLER_UNBUILDABLE_TEST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/rocroller_unbuildable_gtest.cpp
    ${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/rocroller_unbuildable.cpp
)
list(APPEND HIPBLASLT_HOST_UNIT_TEST_SOURCES ${HIPBLASLT_ROCROLLER_UNBUILDABLE_TEST_SOURCES})

# hipblaslt-test is created in clients/CMakeLists.txt before add_subdirectory(tests),
# so the target already exists here.
target_sources(hipblaslt-test PRIVATE ${HIPBLASLT_HOST_UNIT_TEST_SOURCES})

# rocroller_selected.hpp and solution_selection.hpp include "rocblaslt.h".
# That header lives next to the library sources, not on hipblaslt-test's path.
# The internal src/include directory must not be added: it holds a utility.hpp
# that shadows the clients' header of the same name.
set(HIPBLASLT_ROCBLASLT_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../library/src/amd_detail/rocblaslt/include")
target_include_directories(hipblaslt-test PRIVATE "${HIPBLASLT_ROCBLASLT_INCLUDE_DIR}")

# hip::device (not hip::host) is required for compilation as HIP; see
# "Why hip::device" in README.md. This target does not use OpenMP directly, so
# it is not linked here.
add_executable(hipblaslt-test-hostunit ${HIPBLASLT_HOST_UNIT_TEST_SOURCES})

# YAML conversion finds its script and template next to the executable.
set_target_properties(hipblaslt-test-hostunit PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/clients"
)

# roc::tensilelite-host arrives here transitively through roc::hipblaslt anyway;
# naming it is what puts TensileLite's include dirs on this target, including the
# generated tensilelitehost/export.h that Tensile/ContractionProblem.hpp needs.
# hipblaslt-test already links it the same way (see ../../CMakeLists.txt).
target_link_libraries(hipblaslt-test-hostunit
    PRIVATE
        hipblaslt::hipblaslt-clients-common
        hip::device
        roc::tensilelite-host
        GTest::gtest
        GTest::gtest_main
)
target_include_directories(hipblaslt-test-hostunit PRIVATE "${HIPBLASLT_ROCBLASLT_INCLUDE_DIR}")

# rankRocRollerSelectedTiles is not exported from libhipblaslt. The host-unit
# tile test calls it, so both test binaries link the static ranker.
if(NOT WIN32)
    target_link_libraries(hipblaslt-test PRIVATE hipblaslt-rocroller-selection roc::origami)
    target_link_libraries(hipblaslt-test-hostunit PRIVATE hipblaslt-rocroller-selection roc::origami)
endif()

target_compile_definitions(hipblaslt-test-hostunit PRIVATE GOOGLE_TEST)

# The rocRoller host tests include the ranker headers, which include
# rocblaslt.h. hipblaslt-test does not otherwise put that directory on the
# include path. hipblaslt-test already exists (clients/CMakeLists.txt adds it
# before this directory).
foreach(hblt_test_target hipblaslt-test hipblaslt-test-hostunit)
    target_include_directories(${hblt_test_target}
        PRIVATE
            "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/include"
            "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/rocroller/include")
endforeach()

set_source_files_properties(${HIPBLASLT_ROCROLLER_UNBUILDABLE_TEST_SOURCES}
    TARGET_DIRECTORY hipblaslt-test hipblaslt-test-hostunit
    PROPERTIES INCLUDE_DIRECTORIES
        "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/include;${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/rocroller/include;${PROJECT_SOURCE_DIR}/tensilelite/tensilelite/CustomKernels/rocroller"
)
