# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# By-layer C++ test registration for the rocKE engine. Included via
# add_subdirectory(tests) from platform/CMakeLists.txt. Registration remains in
# this directory scope so CTest properties work with the project's CMake 3.16
# minimum; concern-specific definitions live in cmake/ to reduce PR contention.

include("${CMAKE_CURRENT_LIST_DIR}/cmake/CoreTests.cmake")

if(BUILD_TESTING)
  include("${CMAKE_CURRENT_LIST_DIR}/cmake/PortableIrTests.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/cmake/InstanceTests.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/cmake/TestCategoryLabels.cmake")

  if(ROCKE_BUILD_RUST_CODEOBJ)
    add_executable(rocke_native_gemm_code_object
                   runtime/test_native_gemm_code_object.cpp)
    target_link_libraries(rocke_native_gemm_code_object PRIVATE rocke_core)
    rocke_link_codeobj_ffi(rocke_native_gemm_code_object)
    add_test(NAME rocke_native_gemm_code_object
             COMMAND rocke_native_gemm_code_object)
    set_tests_properties(rocke_native_gemm_code_object
                         PROPERTIES LABELS "ckc;integration;host")

    # C++ builder -> C++ serializer -> Rust direct compiler for gfx1151
    # attention, convolution and GEMM; also a per-stage compile-time harness
    # (--reps N --json FILE --dump DIR). The direct compiler now takes the C++
    # conv builder's tile.buffer_load_vN_f16 too, so every case must compile.
    add_executable(rocke_native_direct_code_object
                   runtime/test_native_direct_code_object.cpp)
    # The conv builders live in the library archive since the platform/library split.
    target_link_libraries(rocke_native_direct_code_object
                          PRIVATE rocke_library_core rocke_core)
    rocke_link_codeobj_ffi(rocke_native_direct_code_object)
    add_test(NAME rocke_native_direct_code_object
             COMMAND rocke_native_direct_code_object --reps 3)
    set_tests_properties(rocke_native_direct_code_object
                         PROPERTIES LABELS "ckc;integration;host")
    # The same through a compile session and a streamed input: every mode must
    # give the plain image, and the streamed pieces the serializer's text.
    add_test(NAME rocke_native_direct_code_object_session
             COMMAND rocke_native_direct_code_object --reps 2 --modes plain,session,stream
                     --feed-bytes 4096)
    set_tests_properties(rocke_native_direct_code_object_session
                         PROPERTIES LABELS "ckc;integration;host")
  endif()
endif()
