# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Host-only C++ tests of the library families' C++ mirrors. Registered and
# installed exactly like the engine's own C++ tests (platform/tests), so the
# installed CTest file lists them with the rest.

# Compile the installed emitter as a C client of the C++ library. Only the
# test build needs a C compiler; the engine itself remains C++-only.
enable_language(C)
add_executable(rocke_gfx950_dense_parity_emit ../../tests/parity/attention_dense_gfx950_emit.c)
target_compile_features(rocke_gfx950_dense_parity_emit PRIVATE c_std_11)
target_include_directories(rocke_gfx950_dense_parity_emit PRIVATE "${ROCKE_PARITY_STDIO_DIR}")
target_link_libraries(rocke_gfx950_dense_parity_emit PRIVATE rocke_library_core)
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx950_dense_parity_emit)
set_target_properties(rocke_gfx950_dense_parity_emit PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx950_dense_parity_emit RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
add_executable(rocke_gfx942_dense_parity_emit ../../tests/parity/attention_dense_gfx942_emit.c)
target_compile_features(rocke_gfx942_dense_parity_emit PRIVATE c_std_11)
target_include_directories(rocke_gfx942_dense_parity_emit PRIVATE "${ROCKE_PARITY_STDIO_DIR}")
target_link_libraries(rocke_gfx942_dense_parity_emit PRIVATE rocke_library_core)
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx942_dense_parity_emit)
set_target_properties(rocke_gfx942_dense_parity_emit PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx942_dense_parity_emit RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})

# Stream-K wgrad host helpers and validator gates (auto CTA pool per arch,
# grid, workspace layout, reject reasons): also invisible to the byte-identity
# gate, and the Python-vs-C pytest needs the pybind module CI does not build,
# so the C port is pinned to Python reference vectors here.
add_executable(rocke_wgrad_streamk_host wgrad_streamk_host.cpp)
target_link_libraries(rocke_wgrad_streamk_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_wgrad_streamk_host PRIVATE m)
endif()
add_test(NAME rocke_wgrad_streamk_host COMMAND rocke_wgrad_streamk_host)
set_tests_properties(rocke_wgrad_streamk_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_wgrad_streamk_host)
set_target_properties(rocke_wgrad_streamk_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_wgrad_streamk_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_wgrad_streamk_host)

# Forward implicit-GEMM gates around the gfx950 MFMA split-K, the
# register-prefetch loop and the patch GEMM (parity configs 66..108 of
# conv_implicit_gemm_emit, whose spec table it compiles in): the C++
# verdicts and reasons against Python's. CI checks those configs with the
# Python engine only, and the pybind engine-agreement tests skip there.
if(NOT ROCKE_PARITY_STDIO_DIR)
  message(FATAL_ERROR
          "rocke_conv_implicit_gemm_spec_guards: ROCKE_PARITY_STDIO_DIR is empty, expected "
          "the directory of parity_stdio.h, which platform/CMakeLists.txt sets when it "
          "adds platform/tests")
endif()
add_executable(rocke_conv_implicit_gemm_spec_guards conv_implicit_gemm_spec_guards.cpp)
target_include_directories(rocke_conv_implicit_gemm_spec_guards
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/parity"
                                   "${ROCKE_PARITY_STDIO_DIR}")
target_link_libraries(rocke_conv_implicit_gemm_spec_guards PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_implicit_gemm_spec_guards PRIVATE m)
endif()
add_test(NAME rocke_conv_implicit_gemm_spec_guards
         COMMAND rocke_conv_implicit_gemm_spec_guards)
set_tests_properties(rocke_conv_implicit_gemm_spec_guards PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_implicit_gemm_spec_guards)
set_target_properties(rocke_conv_implicit_gemm_spec_guards
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_implicit_gemm_spec_guards
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_implicit_gemm_spec_guards)

# The capability gate the gfx950 LDS-DMA MFMA direct validators share (fwd pp,
# dgrad pp, fwd flex, tiled wgrad), pinned to Python's texts one capability at
# a time.
add_executable(rocke_conv_direct_pp_mfma_host conv_direct_pp_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_pp_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_pp_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_pp_mfma_host
         COMMAND rocke_conv_direct_pp_mfma_host)
set_tests_properties(rocke_conv_direct_pp_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_pp_mfma_host)
set_target_properties(rocke_conv_direct_pp_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_pp_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_pp_mfma_host)

# Implicit-GEMM dgrad gates of the gfx950 knobs (dtl, prefetch_global_regs,
# chiplet_swizzle on the patch GEMM; parity configs 71..77 and 92..106 of
# conv_implicit_gemm_dgrad_emit, whose spec table it compiles in): the C++
# verdicts and reasons against Python's.
add_executable(rocke_conv_implicit_gemm_dgrad_spec_guards conv_implicit_gemm_dgrad_spec_guards.cpp)
target_include_directories(rocke_conv_implicit_gemm_dgrad_spec_guards
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/parity"
                                   "${ROCKE_PARITY_STDIO_DIR}")
target_link_libraries(rocke_conv_implicit_gemm_dgrad_spec_guards PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_implicit_gemm_dgrad_spec_guards PRIVATE m)
endif()
add_test(NAME rocke_conv_implicit_gemm_dgrad_spec_guards
         COMMAND rocke_conv_implicit_gemm_dgrad_spec_guards)
set_tests_properties(rocke_conv_implicit_gemm_dgrad_spec_guards PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_implicit_gemm_dgrad_spec_guards)
set_target_properties(rocke_conv_implicit_gemm_dgrad_spec_guards
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_implicit_gemm_dgrad_spec_guards
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_implicit_gemm_dgrad_spec_guards)

# The C++ validator of the gfx950 ping-pong direct forward: CI does not build
# the rocke_library_engine extension, so its refusal texts are pinned to
# Python's here.
add_executable(rocke_conv_direct_fwd_pp_mfma_host conv_direct_fwd_pp_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_fwd_pp_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_fwd_pp_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_fwd_pp_mfma_host
         COMMAND rocke_conv_direct_fwd_pp_mfma_host)
set_tests_properties(rocke_conv_direct_fwd_pp_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_fwd_pp_mfma_host)
set_target_properties(rocke_conv_direct_fwd_pp_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_fwd_pp_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_fwd_pp_mfma_host)

# The C++ validator of the gfx950 flattened-pixel implicit-GEMM MFMA direct
# forward: CI does not build the rocke_library_engine extension, so its
# refusal texts are pinned to Python's here.
add_executable(rocke_conv_direct_fwd_flex_mfma_host conv_direct_fwd_flex_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_fwd_flex_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_fwd_flex_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_fwd_flex_mfma_host
         COMMAND rocke_conv_direct_fwd_flex_mfma_host)
set_tests_properties(rocke_conv_direct_fwd_flex_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_fwd_flex_mfma_host)
set_target_properties(rocke_conv_direct_fwd_flex_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_fwd_flex_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_fwd_flex_mfma_host)

# The C++ validator of the gfx950 rows-in-registers MFMA direct
# forward (and its weight-format helper's name and grid): CI does not build the
# rocke_library_engine extension, so its refusal texts are pinned to Python's here.
add_executable(rocke_conv_direct_fwd_rr_mfma_host conv_direct_fwd_rr_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_fwd_rr_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_fwd_rr_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_fwd_rr_mfma_host
         COMMAND rocke_conv_direct_fwd_rr_mfma_host)
set_tests_properties(rocke_conv_direct_fwd_rr_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_fwd_rr_mfma_host)
set_target_properties(rocke_conv_direct_fwd_rr_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_fwd_rr_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_fwd_rr_mfma_host)

# The C++ validator of the gfx950 1-D tap-reuse MFMA direct forward: CI does not build the
# rocke_library_engine extension, so its refusal texts are pinned to Python's here.
add_executable(rocke_conv_direct_fwd_tap1d_mfma_host conv_direct_fwd_tap1d_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_fwd_tap1d_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_fwd_tap1d_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_fwd_tap1d_mfma_host
         COMMAND rocke_conv_direct_fwd_tap1d_mfma_host)
set_tests_properties(rocke_conv_direct_fwd_tap1d_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_fwd_tap1d_mfma_host)
set_target_properties(rocke_conv_direct_fwd_tap1d_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_fwd_tap1d_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_fwd_tap1d_mfma_host)

# Depthwise dgrad entries the byte-identity gate cannot see: the lowering's
# failure path when the kernel name overflows, the pad_w < -1 refusals and
# the per-axis padding in the tiled dgrad kernel name.
add_executable(rocke_conv_direct_dw_dgrad_host conv_direct_dw_dgrad_host.cpp)
target_link_libraries(rocke_conv_direct_dw_dgrad_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_dw_dgrad_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_dw_dgrad_host COMMAND rocke_conv_direct_dw_dgrad_host)
set_tests_properties(rocke_conv_direct_dw_dgrad_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_dw_dgrad_host)
set_target_properties(rocke_conv_direct_dw_dgrad_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_dw_dgrad_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_dw_dgrad_host)

# The C++ validator of the gfx950 ping-pong direct dgrad: CI does not build
# the rocke_library_engine extension, so its refusal texts are pinned to
# Python's here.
add_executable(rocke_conv_direct_dgrad_pp_mfma_host conv_direct_dgrad_pp_mfma_host.cpp)
target_link_libraries(rocke_conv_direct_dgrad_pp_mfma_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_dgrad_pp_mfma_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_dgrad_pp_mfma_host
         COMMAND rocke_conv_direct_dgrad_pp_mfma_host)
set_tests_properties(rocke_conv_direct_dgrad_pp_mfma_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_dgrad_pp_mfma_host)
set_target_properties(rocke_conv_direct_dgrad_pp_mfma_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_dgrad_pp_mfma_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_dgrad_pp_mfma_host)

# Every refusal of the gfx1250 direct wgrad specs (dense wave32,
# image-per-block, small_c, depthwise) in the C++ validators, by reason. The
# byte-identity gate never sees a refused spec; this mirrors the Python cases
# in library/tests/test_direct_wgrad_refusals.py. Both read the refusal texts
# from library/tests/direct_wgrad_refusal_reasons.inc.
add_executable(rocke_conv_direct_wgrad_refusals_host conv_direct_wgrad_refusals_host.cpp)
target_include_directories(rocke_conv_direct_wgrad_refusals_host
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests")
target_link_libraries(rocke_conv_direct_wgrad_refusals_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_wgrad_refusals_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_wgrad_refusals_host
         COMMAND rocke_conv_direct_wgrad_refusals_host)
set_tests_properties(rocke_conv_direct_wgrad_refusals_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_wgrad_refusals_host)
set_target_properties(rocke_conv_direct_wgrad_refusals_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_wgrad_refusals_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_wgrad_refusals_host)

# Native gfx950 dense attention builder ownership and concurrent emission.
find_package(Threads REQUIRED)
add_executable(rocke_gfx950_attention_dense_builder_host gfx950_attention_dense_builder_host.cpp)
target_link_libraries(rocke_gfx950_attention_dense_builder_host PRIVATE rocke_library_core Threads::Threads)
if(UNIX)
  target_link_libraries(rocke_gfx950_attention_dense_builder_host PRIVATE m)
endif()
add_test(NAME rocke_gfx950_attention_dense_builder_host COMMAND rocke_gfx950_attention_dense_builder_host)
set_tests_properties(rocke_gfx950_attention_dense_builder_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx950_attention_dense_builder_host)
set_target_properties(rocke_gfx950_attention_dense_builder_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx950_attention_dense_builder_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_gfx950_attention_dense_builder_host)

# The C++ validators of the gfx950 native-NCHW families (dense fwd / dgrad /
# wgrad, depthwise, patch) and the layout of their public specs: these
# families have no pybind binding, so their refusal texts are pinned to
# Python's here.
add_executable(rocke_conv_direct_nchw_host conv_direct_nchw_host.cpp)
target_link_libraries(rocke_conv_direct_nchw_host PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_conv_direct_nchw_host PRIVATE m)
endif()
add_test(NAME rocke_conv_direct_nchw_host COMMAND rocke_conv_direct_nchw_host)
set_tests_properties(rocke_conv_direct_nchw_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_conv_direct_nchw_host)
set_target_properties(rocke_conv_direct_nchw_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_conv_direct_nchw_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_conv_direct_nchw_host)

# Native gfx942 dense attention builder ownership and concurrent emission.
add_executable(rocke_gfx942_attention_dense_builder_host gfx942_attention_dense_builder_host.cpp)
target_link_libraries(rocke_gfx942_attention_dense_builder_host PRIVATE rocke_library_core Threads::Threads)
if(UNIX)
  target_link_libraries(rocke_gfx942_attention_dense_builder_host PRIVATE m)
endif()
add_test(NAME rocke_gfx942_attention_dense_builder_host COMMAND rocke_gfx942_attention_dense_builder_host)
set_tests_properties(rocke_gfx942_attention_dense_builder_host PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx942_attention_dense_builder_host)
set_target_properties(rocke_gfx942_attention_dense_builder_host
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx942_attention_dense_builder_host
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_gfx942_attention_dense_builder_host)

# Host-only safety tests for the gfx942 chunkwise KDA C++ twin: overflow
# rejections, oversized kernel-name handling, and no-throw extern "C" boundaries.
add_executable(rocke_gfx942_kda_chunkwise_safety test_gfx942_kda_chunkwise_safety.cpp)
target_link_libraries(rocke_gfx942_kda_chunkwise_safety PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_gfx942_kda_chunkwise_safety PRIVATE m)
endif()
add_test(NAME rocke_gfx942_kda_chunkwise_safety COMMAND rocke_gfx942_kda_chunkwise_safety)
set_tests_properties(rocke_gfx942_kda_chunkwise_safety PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx942_kda_chunkwise_safety)
set_target_properties(rocke_gfx942_kda_chunkwise_safety
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx942_kda_chunkwise_safety
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_gfx942_kda_chunkwise_safety)

# Host-only safety tests for the gfx950 chunkwise KDA & GDN C++ twin: overflow
# rejections, oversized kernel-name handling, and no-throw extern "C" boundaries.
add_executable(rocke_gfx950_kda_chunkwise_safety test_gfx950_kda_chunkwise_safety.cpp)
target_link_libraries(rocke_gfx950_kda_chunkwise_safety PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_gfx950_kda_chunkwise_safety PRIVATE m)
endif()
add_test(NAME rocke_gfx950_kda_chunkwise_safety COMMAND rocke_gfx950_kda_chunkwise_safety)
set_tests_properties(rocke_gfx950_kda_chunkwise_safety PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx950_kda_chunkwise_safety)
set_target_properties(rocke_gfx950_kda_chunkwise_safety
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx950_kda_chunkwise_safety
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_gfx950_kda_chunkwise_safety)

# Host-only safety tests for the gfx950 GDN & KDA decode C++ twin: overflow
# rejections, oversized kernel-name handling, and no-throw extern "C" boundaries.
add_executable(rocke_gfx950_gdn_decode_safety test_gfx950_gdn_decode_safety.cpp)
target_link_libraries(rocke_gfx950_gdn_decode_safety PRIVATE rocke_library_core)
if(UNIX)
  target_link_libraries(rocke_gfx950_gdn_decode_safety PRIVATE m)
endif()
add_test(NAME rocke_gfx950_gdn_decode_safety COMMAND rocke_gfx950_gdn_decode_safety)
set_tests_properties(rocke_gfx950_gdn_decode_safety PROPERTIES LABELS "ckc;unit;host")
rocke_cxx_test_installed_name(_rocke_installed_name rocke_gfx950_gdn_decode_safety)
set_target_properties(rocke_gfx950_gdn_decode_safety
                      PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
install(TARGETS rocke_gfx950_gdn_decode_safety
        RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
             rocke_gfx950_gdn_decode_safety)

# YAML tier labels (ROCKE_ENGINE_test_categories_external.yaml lists every
# test above) and the quick timeout. Both reach only tests add_test()'d in the
# calling directory, so platform/tests' own calls do not cover them.
include("${rocke_SOURCE_DIR}/tests/cmake/TestCategoryLabels.cmake")
rocke_set_quick_timeout_on_untimed_tests()
