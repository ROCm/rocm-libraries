# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Instance-layer C++ test registration. Included from the parent
# tests/CMakeLists.txt to preserve its CMake directory scope.

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/tiled_attention_2d_reentrancy.cpp")
  add_executable(rocke_tiled_attention_2d_reentrancy
                 instances/tiled_attention_2d_reentrancy.cpp)
  target_link_libraries(rocke_tiled_attention_2d_reentrancy PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_tiled_attention_2d_reentrancy PRIVATE m)
  endif()
  add_test(NAME rocke_tiled_attention_2d_reentrancy
           COMMAND rocke_tiled_attention_2d_reentrancy)
  set_tests_properties(rocke_tiled_attention_2d_reentrancy
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_tiled_attention_2d_reentrancy)
  set_target_properties(rocke_tiled_attention_2d_reentrancy
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_tiled_attention_2d_reentrancy
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_tiled_attention_2d_reentrancy)
endif()

# The C++ gfx950 tiled-2D builder reads fp8 K from LDS as fp8 and scales it by
# k_scale on every QK path (host only, no GPU). Its pytest twin compares the
# engines only where the rocke_engine binding is built, which CI does not do.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/tiled_attention_2d_gfx950_fp8_k_read.cpp")
  add_executable(rocke_tiled_attention_2d_gfx950_fp8_k_read
                 instances/tiled_attention_2d_gfx950_fp8_k_read.cpp)
  target_link_libraries(rocke_tiled_attention_2d_gfx950_fp8_k_read PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_tiled_attention_2d_gfx950_fp8_k_read PRIVATE m)
  endif()
  add_test(NAME rocke_tiled_attention_2d_gfx950_fp8_k_read
           COMMAND rocke_tiled_attention_2d_gfx950_fp8_k_read)
  set_tests_properties(rocke_tiled_attention_2d_gfx950_fp8_k_read
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_tiled_attention_2d_gfx950_fp8_k_read)
  set_target_properties(rocke_tiled_attention_2d_gfx950_fp8_k_read
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_tiled_attention_2d_gfx950_fp8_k_read
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_tiled_attention_2d_gfx950_fp8_k_read)
endif()

# The C tiled-attention entries refuse bad head counts, and fastKV register-P
# on gfx942, with the Python reason text (host only, no GPU).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/tiled_attention_entry_guards.cpp")
  add_executable(rocke_tiled_attention_entry_guards
                 instances/tiled_attention_entry_guards.cpp)
  target_link_libraries(rocke_tiled_attention_entry_guards PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_tiled_attention_entry_guards PRIVATE m)
  endif()
  add_test(NAME rocke_tiled_attention_entry_guards
           COMMAND rocke_tiled_attention_entry_guards)
  set_tests_properties(rocke_tiled_attention_entry_guards
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_tiled_attention_entry_guards)
  set_target_properties(rocke_tiled_attention_entry_guards
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_tiled_attention_entry_guards
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_tiled_attention_entry_guards)
endif()

# The gfx942 tiled 2D builder's direct-from-HBM K and V knobs: the spec
# refusals and the kernel-name token. The byte-identity gate only compares
# specs both engines accept, so a refusal (or a knob dropped silently) is
# invisible to it.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/gfx942_attention_tiled_2d_hbm_knobs.cpp")
  add_executable(rocke_gfx942_attention_tiled_2d_hbm_knobs
                 instances/gfx942_attention_tiled_2d_hbm_knobs.cpp)
  target_link_libraries(rocke_gfx942_attention_tiled_2d_hbm_knobs PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_gfx942_attention_tiled_2d_hbm_knobs PRIVATE m)
  endif()
  add_test(NAME rocke_gfx942_attention_tiled_2d_hbm_knobs
           COMMAND rocke_gfx942_attention_tiled_2d_hbm_knobs)
  set_tests_properties(rocke_gfx942_attention_tiled_2d_hbm_knobs
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_gfx942_attention_tiled_2d_hbm_knobs)
  set_target_properties(rocke_gfx942_attention_tiled_2d_hbm_knobs
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_gfx942_attention_tiled_2d_hbm_knobs
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_gfx942_attention_tiled_2d_hbm_knobs)
endif()

# The three scalar-attention _lower_to_llvm wrappers take no target, so they
# lower for a fixed one while the lowerer itself rejects a NULL arch. Nothing
# else calls them, so this is the only thing that notices when they stop
# working.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/unified_attention_scalar_lower_to_llvm.cpp")
  add_executable(rocke_unified_attention_scalar_lower_to_llvm
                 instances/unified_attention_scalar_lower_to_llvm.cpp)
  target_link_libraries(rocke_unified_attention_scalar_lower_to_llvm PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_unified_attention_scalar_lower_to_llvm PRIVATE m)
  endif()
  add_test(NAME rocke_unified_attention_scalar_lower_to_llvm
           COMMAND rocke_unified_attention_scalar_lower_to_llvm)
  set_tests_properties(rocke_unified_attention_scalar_lower_to_llvm
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_unified_attention_scalar_lower_to_llvm)
  set_target_properties(rocke_unified_attention_scalar_lower_to_llvm
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_unified_attention_scalar_lower_to_llvm
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_unified_attention_scalar_lower_to_llvm)
endif()

# UnifiedAttentionProblem C port: field defaults, the @property helpers, and
# the selectors' explicit arch argument.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_unified_problem_test.cpp")
  add_executable(rocke_attention_unified_problem
                 instances/attention_unified_problem_test.cpp)
  target_link_libraries(rocke_attention_unified_problem PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_unified_problem PRIVATE m)
  endif()
  add_test(NAME rocke_attention_unified_problem
           COMMAND rocke_attention_unified_problem)
  set_tests_properties(rocke_attention_unified_problem
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_attention_unified_problem)
  set_target_properties(rocke_attention_unified_problem
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_unified_problem
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_unified_problem)
endif()

# Forward attention band helpers (attention_mask_type C port): the right-bound
# check, the kernel-name parts, and the ops each band kind emits.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_mask_type_test.cpp")
  add_executable(rocke_attention_mask_type
                 instances/attention_mask_type_test.cpp)
  target_link_libraries(rocke_attention_mask_type PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_mask_type PRIVATE m)
  endif()
  add_test(NAME rocke_attention_mask_type
           COMMAND rocke_attention_mask_type)
  set_tests_properties(rocke_attention_mask_type
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_attention_mask_type)
  set_target_properties(rocke_attention_mask_type
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_mask_type
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_mask_type)
endif()

# Tiled-2D selectors pinned to the values the Python selectors return.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_unified_selectors_test.cpp")
  add_executable(rocke_attention_unified_selectors
                 instances/attention_unified_selectors_test.cpp)
  target_link_libraries(rocke_attention_unified_selectors PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_unified_selectors PRIVATE m)
  endif()
  add_test(NAME rocke_attention_unified_selectors
           COMMAND rocke_attention_unified_selectors)
  set_tests_properties(rocke_attention_unified_selectors
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_attention_unified_selectors)
  set_target_properties(rocke_attention_unified_selectors
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_unified_selectors
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_unified_selectors)
endif()

# Unified-attention 2D/3D routing and the scalar / tiled-3D coverage gates.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_unified_routing_test.cpp")
  add_executable(rocke_attention_unified_routing
                 instances/attention_unified_routing_test.cpp)
  target_link_libraries(rocke_attention_unified_routing PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_unified_routing PRIVATE m)
  endif()
  add_test(NAME rocke_attention_unified_routing
           COMMAND rocke_attention_unified_routing)
  set_tests_properties(rocke_attention_unified_routing
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_attention_unified_routing)
  set_target_properties(rocke_attention_unified_routing
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_unified_routing
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_unified_routing)
endif()

# The gfx942 4-warp GQA lower-to-LLVM entry: output, ownership and refusals.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/gfx942_attention_4warp_gqa_lower_to_llvm.cpp")
  add_executable(rocke_gfx942_attention_4warp_gqa_lower_to_llvm
                 instances/gfx942_attention_4warp_gqa_lower_to_llvm.cpp)
  target_link_libraries(rocke_gfx942_attention_4warp_gqa_lower_to_llvm PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_gfx942_attention_4warp_gqa_lower_to_llvm PRIVATE m)
  endif()
  add_test(NAME rocke_gfx942_attention_4warp_gqa_lower_to_llvm
           COMMAND rocke_gfx942_attention_4warp_gqa_lower_to_llvm)
  set_tests_properties(rocke_gfx942_attention_4warp_gqa_lower_to_llvm
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name
                                rocke_gfx942_attention_4warp_gqa_lower_to_llvm)
  set_target_properties(rocke_gfx942_attention_4warp_gqa_lower_to_llvm
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_gfx942_attention_4warp_gqa_lower_to_llvm
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_gfx942_attention_4warp_gqa_lower_to_llvm)
endif()

# Spec-validation parity for the two C++ fused-MoE mega builders: the
# whole-kernel LDS budget, the scaled-f8f6f4 arch gate and the fp8 wave-size
# gate. The byte-identity gate only compares specs both engines accept, so an
# acceptance divergence from the Python validators is invisible to it.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/moe_fused_mega_spec_guards.cpp")
  add_executable(rocke_moe_fused_mega_spec_guards
                 instances/moe_fused_mega_spec_guards.cpp)
  target_link_libraries(rocke_moe_fused_mega_spec_guards PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_moe_fused_mega_spec_guards PRIVATE m)
  endif()
  add_test(NAME rocke_moe_fused_mega_spec_guards
           COMMAND rocke_moe_fused_mega_spec_guards)
  set_tests_properties(rocke_moe_fused_mega_spec_guards
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_moe_fused_mega_spec_guards)
  set_target_properties(rocke_moe_fused_mega_spec_guards
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_moe_fused_mega_spec_guards
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_moe_fused_mega_spec_guards)
endif()

# gfx942 tiled-attention spec guards: same acceptance-divergence blind spot as
# above, for the 2D/3D __post_init__ ports and supports_tiled_2d.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_tiled_2d_gfx942_spec_guards.cpp")
  add_executable(rocke_attention_tiled_2d_gfx942_spec_guards
                 instances/attention_tiled_2d_gfx942_spec_guards.cpp)
  target_link_libraries(rocke_attention_tiled_2d_gfx942_spec_guards PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_tiled_2d_gfx942_spec_guards PRIVATE m)
  endif()
  add_test(NAME rocke_attention_tiled_2d_gfx942_spec_guards
           COMMAND rocke_attention_tiled_2d_gfx942_spec_guards)
  set_tests_properties(rocke_attention_tiled_2d_gfx942_spec_guards
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_attention_tiled_2d_gfx942_spec_guards)
  set_target_properties(rocke_attention_tiled_2d_gfx942_spec_guards
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_tiled_2d_gfx942_spec_guards
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_tiled_2d_gfx942_spec_guards)
endif()

# Universal GEMM gfx1250 rules (fp8/bf8 storage, the Tensor Data Mover, the TDM
# K-loop traits, the cshuffle LDS budget) with their reason strings. The pybind
# test that compares them with Python skips in CI, where the binding is not built.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/gemm_universal_spec_guards.cpp")
  add_executable(rocke_gemm_universal_spec_guards
                 instances/gemm_universal_spec_guards.cpp)
  target_link_libraries(rocke_gemm_universal_spec_guards PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_gemm_universal_spec_guards PRIVATE m)
  endif()
  add_test(NAME rocke_gemm_universal_spec_guards
           COMMAND rocke_gemm_universal_spec_guards)
  set_tests_properties(rocke_gemm_universal_spec_guards
                       PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_gemm_universal_spec_guards)
  set_target_properties(rocke_gemm_universal_spec_guards
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_gemm_universal_spec_guards
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_gemm_universal_spec_guards)
endif()

# Two spec refusals of the C++ engine with their reason strings (pooling bf16,
# a multi-D GEMM whose D dtype is not the C dtype), which the byte-identity
# gate cannot see because neither engine builds those specs.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/spec_refusal_guards.cpp")
  add_executable(rocke_spec_refusal_guards instances/spec_refusal_guards.cpp)
  target_link_libraries(rocke_spec_refusal_guards PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_spec_refusal_guards PRIVATE m)
  endif()
  add_test(NAME rocke_spec_refusal_guards COMMAND rocke_spec_refusal_guards)
  set_tests_properties(rocke_spec_refusal_guards PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_spec_refusal_guards)
  set_target_properties(rocke_spec_refusal_guards
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_spec_refusal_guards
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_spec_refusal_guards)
endif()

# The MX GEMM's C grid for an unset workgroup tile, which no Python caller
# reaches.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/mx_gemm_host.cpp")
  add_executable(rocke_mx_gemm_host instances/mx_gemm_host.cpp)
  target_link_libraries(rocke_mx_gemm_host PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_mx_gemm_host PRIVATE m)
  endif()
  add_test(NAME rocke_mx_gemm_host COMMAND rocke_mx_gemm_host)
  set_tests_properties(rocke_mx_gemm_host PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_mx_gemm_host)
  set_target_properties(rocke_mx_gemm_host
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_mx_gemm_host
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_mx_gemm_host)
endif()

# Host-side stream-K partition math: the launch grid it sizes is invisible to
# the byte-identity gate, so the C port is pinned to the Python reference
# vectors here (mirrors tests/instances/test_streamk_iter_partition.py).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/streamk_iter_partition.cpp")
  add_executable(rocke_streamk_iter_partition instances/streamk_iter_partition.cpp)
  target_link_libraries(rocke_streamk_iter_partition PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_streamk_iter_partition PRIVATE m)
  endif()
  add_test(NAME rocke_streamk_iter_partition COMMAND rocke_streamk_iter_partition)
  set_tests_properties(rocke_streamk_iter_partition PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_streamk_iter_partition)
  set_target_properties(rocke_streamk_iter_partition
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_streamk_iter_partition
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_streamk_iter_partition)
endif()

# Shared dense attention spec (validator, preflight, kernel name): the reject
# reasons never reach the emitted IR, so the byte-identity gate cannot see a
# divergence in them. Both engines are pinned to one vectors file. It is the C
# ABI's contract, so platform owns it (tests/golden/); the library test
# test_attention_dense_spec_vectors.py regenerates it and checks the Python
# against it (library -> platform, the allowed direction). The file is embedded
# into this binary at configure time so the installed test needs no data path.
function(rocke_add_embedded_vectors_test name source json)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    return()
  endif()
  set(vectors "${CMAKE_CURRENT_SOURCE_DIR}/${json}")
  get_filename_component(stem "${json}" NAME_WE)
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(inc "${generated}/${stem}.inc")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${vectors}")
  file(READ "${vectors}" hex HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)"
                       "\\1\n" bytes "${bytes}")
  # Only replace the included file when the bytes actually change.
  file(WRITE "${inc}.tmp" "${bytes}\n")
  configure_file("${inc}.tmp" "${inc}" COPYONLY)

  add_executable(${name} "${source}")
  target_include_directories(${name} PRIVATE "${generated}")
  target_link_libraries(${name} PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(${name} PRIVATE m)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(installed_name ${name})
  set_target_properties(${name} PROPERTIES OUTPUT_NAME "${installed_name}")
  install(TARGETS ${name} RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS ${name})
endfunction()

rocke_add_embedded_vectors_test(rocke_attention_dense_spec
  instances/test_attention_dense_spec.cpp golden/attention_dense_spec_vectors.json)
rocke_add_embedded_vectors_test(rocke_attention_dense_gfx950_spec
  instances/test_attention_dense_gfx950_spec.cpp golden/attention_dense_gfx950_spec_vectors.json)
rocke_add_embedded_vectors_test(rocke_attention_dense_gfx942_spec
  instances/test_attention_dense_gfx942_spec.cpp golden/attention_dense_gfx942_spec_vectors.json)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/test_attention_dense_helpers.cpp")
  add_executable(rocke_attention_dense_helpers instances/test_attention_dense_helpers.cpp)
  target_link_libraries(rocke_attention_dense_helpers PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_dense_helpers PRIVATE m)
  endif()
  add_test(NAME rocke_attention_dense_helpers COMMAND rocke_attention_dense_helpers)
  set_tests_properties(rocke_attention_dense_helpers PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_attention_dense_helpers)
  set_target_properties(rocke_attention_dense_helpers
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_dense_helpers
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_dense_helpers)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/test_sha256.cpp")
  add_executable(rocke_sha256 instances/test_sha256.cpp)
  target_link_libraries(rocke_sha256 PRIVATE rocke_core)
  add_test(NAME rocke_sha256 COMMAND rocke_sha256)
  set_tests_properties(rocke_sha256 PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_sha256)
  set_target_properties(rocke_sha256 PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_sha256 RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS rocke_sha256)
endif()

# RDNA split-KV WMMA decode host helpers (split count, pack groups, row
# tiles, grids, workspace layout, spec resolution, kernel names, LDS budget):
# the C API mirrors the Python launch plan for C callers, and the
# byte-identity gate never sees them, so the C port is pinned to Python
# reference vectors here.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/wmma_fmha_decode_host.cpp")
  add_executable(rocke_wmma_fmha_decode_host instances/wmma_fmha_decode_host.cpp)
  target_link_libraries(rocke_wmma_fmha_decode_host PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_wmma_fmha_decode_host PRIVATE m)
  endif()
  add_test(NAME rocke_wmma_fmha_decode_host COMMAND rocke_wmma_fmha_decode_host)
  set_tests_properties(rocke_wmma_fmha_decode_host PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_wmma_fmha_decode_host)
  set_target_properties(rocke_wmma_fmha_decode_host
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_wmma_fmha_decode_host
          RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_wmma_fmha_decode_host)
endif()

# A C spec is a plain struct: a caller can edit a field after *_spec_init, or
# skip init. The unified, dense and dense-dQ validators re-run __post_init__,
# so a misspelled page_mode / persist_decode is refused instead of normalised.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_bwd_spec_reinit.cpp")
  add_executable(rocke_attention_bwd_spec_reinit instances/attention_bwd_spec_reinit.cpp)
  target_link_libraries(rocke_attention_bwd_spec_reinit PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_bwd_spec_reinit PRIVATE m)
  endif()
  add_test(NAME rocke_attention_bwd_spec_reinit COMMAND rocke_attention_bwd_spec_reinit)
  set_tests_properties(rocke_attention_bwd_spec_reinit PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_attention_bwd_spec_reinit)
  set_target_properties(rocke_attention_bwd_spec_reinit
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_bwd_spec_reinit RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_bwd_spec_reinit)
endif()

# The ring slot schedule's C entry refuses an unknown path or a depth below 1
# instead of reading it as the register path.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_bwd_ring_slot_schedule.cpp")
  add_executable(rocke_attention_bwd_ring_slot_schedule instances/attention_bwd_ring_slot_schedule.cpp)
  target_link_libraries(rocke_attention_bwd_ring_slot_schedule PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_bwd_ring_slot_schedule PRIVATE m)
  endif()
  add_test(NAME rocke_attention_bwd_ring_slot_schedule COMMAND rocke_attention_bwd_ring_slot_schedule)
  set_tests_properties(rocke_attention_bwd_ring_slot_schedule PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_attention_bwd_ring_slot_schedule)
  set_target_properties(rocke_attention_bwd_ring_slot_schedule
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_bwd_ring_slot_schedule RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_bwd_ring_slot_schedule)
endif()

# DmaSlabLayout sizes and offsets are 64-bit (Python's ints never wrap):
# the case past 2^31 bytes a 32-bit build returned as -57.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/instances/attention_bwd_dma_slab_int64.cpp")
  add_executable(rocke_attention_bwd_dma_slab_int64 instances/attention_bwd_dma_slab_int64.cpp)
  target_link_libraries(rocke_attention_bwd_dma_slab_int64 PRIVATE rocke_core)
  if(UNIX)
    target_link_libraries(rocke_attention_bwd_dma_slab_int64 PRIVATE m)
  endif()
  add_test(NAME rocke_attention_bwd_dma_slab_int64 COMMAND rocke_attention_bwd_dma_slab_int64)
  set_tests_properties(rocke_attention_bwd_dma_slab_int64 PROPERTIES LABELS "ckc;unit;host")
  rocke_cxx_test_installed_name(_rocke_installed_name rocke_attention_bwd_dma_slab_int64)
  set_target_properties(rocke_attention_bwd_dma_slab_int64
                        PROPERTIES OUTPUT_NAME "${_rocke_installed_name}")
  install(TARGETS rocke_attention_bwd_dma_slab_int64 RUNTIME DESTINATION ${ROCKE_CXX_TEST_INSTALL_DIR})
  set_property(GLOBAL APPEND PROPERTY ROCKE_INSTALL_TEST_TARGETS
               rocke_attention_bwd_dma_slab_int64)
endif()
