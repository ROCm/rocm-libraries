# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

include(HostNumericsTestDependencies)
include(GoogleTest)

add_executable(hostnumerics-layout-assignment-test layout_assignment_test.cpp)
target_link_libraries(hostnumerics-layout-assignment-test PRIVATE roc::hostnumerics-core)
add_test(NAME hostnumerics-layout-assignment-test COMMAND hostnumerics-layout-assignment-test)

include(CoreTestSources.cmake)
add_executable(hostnumerics-core-tests ${hostnumerics_core_test_sources})
target_link_libraries(hostnumerics-core-tests PRIVATE roc::hostnumerics-core GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-core-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics-core."
    # Exercise the uneven partition in the 25,000-element reshape copy.
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=6"
)

add_executable(hostnumerics-arithmetic-tests arithmetic_test.cpp)
target_link_libraries(hostnumerics-arithmetic-tests PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-arithmetic-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-axis-reduction-tests axis_reduction_test.cpp)
target_link_libraries(hostnumerics-axis-reduction-tests PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-axis-reduction-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-scalar-ulp-tests scalar_ulp_test.cpp)
target_link_libraries(hostnumerics-scalar-ulp-tests PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-scalar-ulp-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-mx-storage-tests mx_storage_test.cpp)
target_link_libraries(hostnumerics-mx-storage-tests PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-mx-storage-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-sentinel-tests sentinel_test.cpp)
target_link_libraries(hostnumerics-sentinel-tests PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-sentinel-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-two-of-four-metadata-tests two_of_four_metadata_test.cpp)
target_link_libraries(hostnumerics-two-of-four-metadata-tests
    PRIVATE roc::hostnumerics GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-two-of-four-metadata-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics."
)

add_executable(hostnumerics-amd-gpu-layout-tests amd_gpu_mx_layout_test.cpp)
target_link_libraries(hostnumerics-amd-gpu-layout-tests
    PRIVATE roc::hostnumerics-amd-gpu-layout GTest::gtest_main)
gtest_discover_tests(
    hostnumerics-amd-gpu-layout-tests
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "hostnumerics-amd-gpu-layout."
)

include(HostNumericsExpectedParity)
