# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Examples: example kernels (vector_add/) and programs for the C API (docs/c-api.md). Each program links
# libjitkc and the HIP runtime, and is registered as a gpu-labelled test that runs it on JITKC_TEST_TARGET.
if(NOT JITKC_HIP_LIB)
  # Registered unbuilt: it requires jitkc_prerequisite_hip_runtime, which fails and names the missing library.
  add_test(NAME jitkc_example_c_api_vecadd COMMAND ${CMAKE_COMMAND} -E false)
  set_tests_properties(jitkc_example_c_api_vecadd PROPERTIES LABELS "gpu")
  jitkc_kernel_tree_test_environment()
  return()
endif()
enable_language(C)
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  # HIP's headers are not C under cl.exe (amd_hip_vector_types.h declares templates when _MSC_VER is set and
  # __has_attribute is not); clang-cl compiles them as C.
  message(STATUS "jitkc: the C API example needs a C compiler HIP's headers support (clang-cl, not cl); not built")
  return()
endif()

add_executable(jitkc_example_c_api_vecadd c_api_vecadd/main.c)
set_target_properties(jitkc_example_c_api_vecadd PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_include_directories(jitkc_example_c_api_vecadd SYSTEM PRIVATE ${ROCM_PATH}/include)
target_compile_definitions(jitkc_example_c_api_vecadd
  PRIVATE JITKC_EXAMPLE_DESCRIPTOR="${CMAKE_CURRENT_SOURCE_DIR}/vector_add/vector_add.jitkcd.json")
target_link_libraries(jitkc_example_c_api_vecadd PRIVATE jitkc ${JITKC_HIP_LIB})

jitkc_gpu_test(jitkc_example_c_api_vecadd $<TARGET_FILE:jitkc_example_c_api_vecadd>
             ${CMAKE_CURRENT_SOURCE_DIR}/vector_add/vector_add.jitkcd.json ${JITKC_TEST_TARGET})
# libjitkc finds its worker through JITKC_WORKER_PATH where a host build put it elsewhere (cmake/JitkcTests.cmake).
jitkc_kernel_tree_test_environment()
