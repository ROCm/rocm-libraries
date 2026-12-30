# ########################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ########################################################################

#
# rocsparse-unit-test : fast, GPU-independent unit tests for individual
# host-side library components.
#
# This target is intentionally separate from rocsparse-test (the YAML/Arguments
# driven integration suite). It does NOT use the gentest data pipeline, does not
# require a GPU to run, and links only what each unit needs.
#
# Only builds in-tree (NOT BUILD_CLIENTS_ONLY), because it reaches into the
# library's private headers/sources under ../../library/src.
#
if(BUILD_CLIENTS_ONLY)
  message(STATUS "Skipping rocsparse-unit-test (requires in-tree build for library internals)")
  return()
endif()

# Unit-test sources (the tests themselves + a minimal gtest main).
#
# Per-area host-only tests are added from cmake/unit_tests_<area>.cmake; see the
# per-area foreach below.
set(ROCSPARSE_UNIT_TEST_SOURCES
  rocsparse_unit_test_main.cpp
  unit_test_enum_traits.cpp
  unit_test_indextype_utils.cpp
  unit_test_datatype_utils.cpp
  unit_test_csrmv_adaptive_analysis.cpp
  # gtsv_no_pivot medium-path launch chunks (gtsv_nopivot_index.hpp) [ROCM-33382]
  unit_test_gtsv_nopivot_index.cpp
)

# Host-pure library translation units under test. These are compiled directly
# into the unit-test binary because librocsparse is built with hidden symbol
# visibility, so their (non-static, header-declared) symbols are not exported
# for external linking. This keeps the prototype free of any library source
# changes (Symbol-access Option A in the design doc).
set(ROCSPARSE_UNIT_TEST_LIB_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_indextype_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_datatype_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_adaptive_analysis.cpp
)

add_executable(rocsparse-unit-test
  ${ROCSPARSE_UNIT_TEST_SOURCES}
  ${ROCSPARSE_UNIT_TEST_LIB_SOURCES}
)

# This target compiles a few library .cpp translation units directly
# (ROCSPARSE_UNIT_TEST_LIB_SOURCES). Those files decorate public entry points
# with ROCSPARSE_EXPORT, which the generated rocsparse-export.h expands to a
# dllexport/dllimport (Windows) or default-visibility (Linux) attribute. Applying
# an export/import attribute to a *definition* compiled into this executable is
# ill-formed on Windows ("dllimport cannot be applied to non-inline function
# definition"). Defining ROCSPARSE_STATIC_DEFINE makes rocsparse-export.h expand
# ROCSPARSE_EXPORT (and *_NO_EXPORT) to nothing on every platform, which is
# correct here: these TUs are compiled *into* the test binary, not consumed from
# the shared library. Test-only; no library change.
target_compile_definitions(rocsparse-unit-test
  PRIVATE GOOGLE_TEST ROCSPARSE_STATIC_DEFINE ROCSPARSE_KEEP_INTERNAL_U16)
target_compile_options(rocsparse-unit-test PRIVATE
  -Wno-deprecated
  -Wno-unused-command-line-argument
)

# Private library headers (for the utilities under test) + public interface
# headers (rocsparse-types.h etc.) come transitively from roc::rocsparse.
target_include_directories(rocsparse-unit-test PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/include>
)

# roc::rocsparse is linked for its INTERFACE include dirs (public types) and so
# future unit tests can reach exported symbols; hip::host provides HIP headers
# pulled in transitively by rocsparse-types.h.
target_link_libraries(rocsparse-unit-test PRIVATE
  GTest::gtest
  roc::rocsparse
  hip::host
)

apply_omp_settings(rocsparse-unit-test)

set_target_properties(rocsparse-unit-test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/staging"
)

# TheRock's test artifact includes bin/rocsparse/** and bin/rocsparse-test*,
# and ctest runs from bin/rocsparse. These binaries do not match
# bin/rocsparse-test*, so install them beside CTestTestfile.cmake. That is one
# directory deeper than the other clients, so the RPATH gains an extra "..".
function(rocsparse_install_unit_test target)
  # TheRock's post-configure hook rewrites INSTALL_RPATH for every executable
  # as if it lived in bin/. These binaries are installed in bin/rocsparse/, so
  # tell that hook the real directory. It then emits $ORIGIN/../../lib, which
  # reaches the same lib/ that rocsparse-test finds via $ORIGIN/../lib.
  set_property(TARGET ${target} PROPERTY THEROCK_INSTALL_RPATH_ORIGIN
    "${CMAKE_INSTALL_BINDIR}/rocsparse")
  if(NOT WIN32)
    set_property(TARGET ${target} PROPERTY INSTALL_RPATH
      "$ORIGIN/../../llvm/lib"
      "$ORIGIN/../../lib"
      "$ORIGIN/../../lib/rocsparse-clients/lib")
  endif()
  # Windows has no RPATH. The same directories are prepended to PATH in the
  # installed CTestTestfile below, because ctest runs from bin/rocsparse/.
  install(
    TARGETS ${target}
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}/rocsparse"
    COMPONENT tests)
endfunction()

# CTest registration. enable_testing() is already invoked at the top-level
# project scope (projects/rocsparse/CMakeLists.txt, guarded by BUILD_CLIENTS_TESTS).
# Tier labels are applied with the device binary below, so ctest -L quick
# (and standard / comprehensive / full) runs this target.
add_test(NAME rocsparse-unit-test COMMAND rocsparse-unit-test)

rocsparse_install_unit_test(rocsparse-unit-test)

# ---------------------------------------------------------------------------
# rocsparse-unit-test-device : GPU (device) unit tests.
#
# A SEPARATE binary from rocsparse-unit-test so the latter stays fast and
# GPU-independent. This target links hip::device (which supplies `-x hip` and
# `--offload-arch`) and launches individual library kernels in isolation, or
# drives the public API host paths that need a real device. It MUST run on a
# GPU (via the serializer, e.g. HIP_VISIBLE_DEVICES=0 gpu-run).
#
# Subsequent per-area unit-test branches append their device / host-path
# sources to ROCSPARSE_UNIT_TEST_DEVICE_SOURCES (and, for the internal
# primitives, ROCSPARSE_UNIT_TEST_PRIMITIVE_SOURCES) below.
# ---------------------------------------------------------------------------
set(ROCSPARSE_UNIT_TEST_DEVICE_SOURCES
  rocsparse_unit_test_main.cpp
  unit_test_host_conversion_generic.cpp
  unit_test_host_conversion_sort.cpp
  # --- check_matrix_ell with m * ell_width above INT32_MAX [AISPARSE-681]
  unit_test_host_check_matrix_ell_large.cpp
  # --- Core/misc unit tests (level1, aux, generic, info, reordering) [AISPARSE-644]
  # Distinct anchor (right after the conversion group) so this leaf does not
  # conflict with sibling unit-test branches that append after
  # rocsparse_unit_test_main or at the end of the level-2 group.
  unit_test_device_level1.cpp
  unit_test_primitives.cpp
  unit_test_host_level1_generic.cpp
  unit_test_host_level1_legacy.cpp
  unit_test_host_auxiliary.cpp
  unit_test_host_info.cpp
  unit_test_host_generic.cpp
  unit_test_host_generic_shapes.cpp
  unit_test_host_reordering.cpp
  unit_test_internal_collectives_blockreduce.cpp
  unit_test_internal_collectives_warpreduce.cpp
  unit_test_internal_collectives_segmented.cpp
  unit_test_internal_collectives_search.cpp
  unit_test_internal_collectives_shfl.cpp
  # read_first_lane 64-bit truncation (append-only leaf)
  unit_test_internal_collectives_readfirstlane.cpp
  # Per-axis grid-size helpers in rocsparse_grid.hpp (append-only leaf)
  unit_test_internal_grid.cpp
  # dispatch_grid_stride_x variant selection in rocsparse_grid.hpp (append-only leaf)
  unit_test_internal_grid_dispatch.cpp
  # grid_x_chunk and the incomplete factorizations that walk it [AISPARSE-692-694]
  unit_test_internal_grid_x.cpp
  unit_test_internal_precond_grid_x_chunk.cpp
  unit_test_internal_collectives_boost.cpp
  # --- Dense element-count grids of the shared common helpers [AISPARSE-699] -
  # Distinct anchor at the end of the list so this leaf does not conflict with
  # the sibling unit-test branches above. Needs rocsparse_common.cpp compiled in
  # (appended to ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES below).
  unit_test_internal_common_dense_grids.cpp
  # --- Block-index arithmetic of the remaining common launches [AISPARSE-700] -
  # Appended after the AISPARSE-699 leaf above, same reasoning. Needs
  # rocsparse_valset.cpp (already listed) and rocsparse_singularity.cpp compiled
  # in (appended to ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES below).
  unit_test_internal_common_large_grids.cpp
  unit_test_internal_common_bsr_ind.cpp
  unit_test_internal_infostructs.cpp
  #10156: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_precond_direct.cpp
  unit_test_internal_hostblocks_bitops.cpp
  unit_test_internal_hostblocks_csrmm_alg.cpp
  #10152: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_extra_csrgemm.cpp
  unit_test_internal_hostblocks_indextype.cpp
  unit_test_internal_hostblocks_itilu0.cpp
  #10153: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_extra_bsrgemm.cpp
  # --- csrgemm / bsrgemm calc grid.x clamps [AISPARSE-677] -----------------
  # Distinct anchor (after the bsrgemm host tests) so this leaf does not conflict
  # with the sibling grid-clamp branches that append at the end of the list.
  # Drives the public rocsparse_spgemm entry point with
  # handle->properties.maxGridSize[0] shrunk; no compile-in TUs.
  unit_test_internal_extra_gemm_calc_grids.cpp
  # --- AISPARSE-654: forced-clamp coverage of rocsparse::conjugate ------------
  # Distinct anchor at the end of the device source list. Needs
  # rocsparse_conjugate.cpp compiled in (see ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES).
  unit_test_internal_common_conjugate.cpp
  # --- AISPARSE-649: forced-clamp coverage of gthr_strided_batched ----------
  # Needs rocsparse_gthr_impl.cpp compiled in (see
  # ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES).
  unit_test_internal_level1_gthr_grids.cpp
  # --- AISPARSE-656: bsrsv solve with a clamped grid ------------------------
  # Drives the public rocsparse_dbsrsv_* entry points; no compile-in TUs.
  unit_test_internal_level2_bsrsv_clamped_grid.cpp
  # Residual in-scope internal-routine coverage: device __global__ wrappers for
  # collective/atomic/hash device helpers, plus host-path primitive helpers.
  # unit_test_internal_primitives_host_extras.cpp additionally needs the
  # segmented-radix-sort / radix-sort-pairs primitive TUs compiled in (appended
  # to ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES below) so this leaf links standalone.
  unit_test_internal_collective_extras_wfreduce.cpp
  unit_test_internal_collective_extras_atomics.cpp
  unit_test_internal_collective_extras_elementwise.cpp
  unit_test_internal_collective_extras_nontemporal.cpp
  unit_test_internal_collective_extras_lower_bound.cpp
  #10155: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_precond_itilu0.cpp
  unit_test_internal_collective_extras_insert.cpp
  unit_test_internal_primitives_host_extras.cpp
  # Host-path C-API coverage for previously-untested in-scope routines. These
  # drive public entry points so the host dispatch/validation/buffer-size code
  # in librocsparse (already coverage-instrumented) is counted. They link
  # roc::rocsparse directly, so they need no compile-in library TUs.
  unit_test_internal_util_checkmatrix.cpp
  # --- AISPARSE-698: CSR validator launch-grid overflow regression -----------
  # Distinct anchor at the very end of the device source list so this leaf does
  # not conflict with the sibling unit-test branches that append above.
  # Drives the public rocsparse_scheck_matrix_csr / rocsparse_check_spmat entry
  # points on a (2^29 + 1)-row matrix and on small matrices with a forced grid
  # clamp; links roc::rocsparse, no compile-in TUs.
  unit_test_internal_util_checkmatrix_csr_large.cpp
  #10149: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_conversion_bsr.cpp
  # --- Dense conversion grid.x clamps [AISPARSE-687] ------------------------
  # Distinct anchor (after the BSR conversion host tests) so this leaf does not
  # conflict with the sibling grid-clamp branches. Drives the public
  # rocsparse_dense_to_sparse and rocsparse_Xcoo2dense entry points with
  # handle->properties.maxGridSize[0] shrunk; no compile-in TUs.
  unit_test_internal_conversion_dense_grids.cpp
  # --- csr2bsr / csr2bsr_nnz / bsr2csr block-row grid.x clamps [AISPARSE-703]
  # Distinct anchor (after the BSR conversion host tests) so this leaf does not
  # conflict with the sibling grid-clamp branches that append at the end of the
  # list. Drives the public rocsparse_sparse_to_sparse entry point with
  # handle->properties.maxGridSize[0] shrunk; no compile-in TUs.
  unit_test_internal_conversion_bsr_grids.cpp
  unit_test_internal_conversion_extras.cpp
  # --- Grid-stride assign helpers [AISPARSE-696/697] ------------------------
  # Distinct anchor at the end of the list so this leaf does not conflict with
  # sibling unit-test branches that append after rocsparse_unit_test_main or in
  # the level-2 group. Exercises rocsparse::assign_async / assign_device_async
  # (compiled in via rocsparse_assign_async.cpp below) and the ceil_div helper
  # in rocsparse_grid.hpp.
  unit_test_internal_assign_async.cpp
  # grid-stride loops of csrmm row_split and coomm (column panels on grid.y,
  # batches on grid.z/y, the coo_segmented reduce on grid.x), driven through
  # rocsparse_spmm with the matching maxGridSize entries shrunk, plus f16/bf16
  # output with odd batch strides [AISPARSE-668/696].
  unit_test_internal_level3_mm_grid_y.cpp
  unit_test_internal_conversion_csr2csc_buffer.cpp
  unit_test_internal_extra_geam.cpp
  # gebsrmv / gebsr2csr / bsrgeam grid.x clamp
  unit_test_internal_gebsr_grid_clamp.cpp
  unit_test_internal_extra_csrgemm_bitmap.cpp
  # --- bsrgemm scaling-copy grid.x clamp [AISPARSE-676] ---------------------
  # Distinct anchor (after the geam internal tests) so this leaf does not
  # conflict with the sibling grid-clamp branches. Drives the public
  # rocsparse_Xbsrgemm entry point with handle->properties.maxGridSize[0]
  # shrunk; no compile-in TUs.
  unit_test_internal_extra_bsrgemm_scal_grids.cpp
  #10154: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_extra_geam.cpp
  unit_test_internal_level3_sddmm.cpp
  # --- sddmm grid clamp / grid stride [AISPARSE-673] ------------------------
  # Distinct anchor at the very end of the list so this leaf does not conflict
  # with the sibling large-grid branches that append after their own groups.
  # Drives rocsparse_sddmm through roc::rocsparse with a shrunken
  # handle->properties.maxGridSize[0], plus a direct launch of the CSR/CSC
  # dense-sample kernel; no compile-in library TUs.
  unit_test_internal_level3_sddmm_grid_clamp.cpp
  unit_test_internal_level3_bsrmm.cpp
  # bsrmm grid.x/grid.y and coomm block reduce forced clamp [AISPARSE-665/704]
  unit_test_internal_level3_bsrmm_grids.cpp
  #10158: distinct anchor to avoid stacked-branch merge conflicts
  unit_test_host_level3.cpp
  # bsrsm solve / copy_scale / bsr_gather forced grid.x clamp [AISPARSE-670]
  unit_test_internal_level3_bsrsm.cpp
  unit_test_internal_level2_extras.cpp
  # csrmv LRB / adaptive partial_scale_y forced grid.x clamp [AISPARSE-662]
  unit_test_internal_level2_csrmv_lrb_grids.cpp
  # csrmv adaptive row-block count vs. the dispatch limit (append-only leaf)
  unit_test_internal_level2_csrmv_adaptive_limit.cpp
  # --- Level 2 (SpMV/gebsrmv) public C-API host tests [AISPARSE-642] --------
  # Distinct anchor (end of the level-2 group) so this leaf does not conflict
  # with sibling unit-test branches that append after rocsparse_unit_test_main.
  # Drives public entry points, linking roc::rocsparse; no compile-in TUs.
  unit_test_host_level2.cpp
  # --- ELL triangular solve / sliced-ELL SpMV [ROCM-33114] ------------------
  # Distinct anchor (right after the level-2 host tests) so this leaf does not
  # conflict with sibling unit-test branches. Drives rocsparse_sptrsv on
  # rocsparse_format_ell and rocsparse_v2_spmv on rocsparse_format_sell
  # through the public generic descriptor API; no compile-in TUs.
  unit_test_internal_level2_ell_sell.cpp
  # bsrxmv / bsrmv block-row grid clamp, through the public entry points.
  unit_test_internal_level2_bsrxmv_grid.cpp
  # csrsv analysis and solve chunk loops on a forced grid.x clamp [AISPARSE-931]
  unit_test_internal_level2_csrsv_grid_x_chunk.cpp
  # --- csr2ell strided-batched grid.y clamp regression [AISPARSE-683] -------
  # Distinct anchor at the end of the list so this leaf does not conflict with
  # sibling branches appending elsewhere. Needs the defining library TU in
  # ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES below.
  unit_test_internal_conversion_csr2ell_batch.cpp
  # AISPARSE-669: distinct anchor to avoid stacked-branch merge conflicts.
  # Launches rocsparse::csrsm (csrsm_device.h) directly on an undersized grid;
  # header-only, so it needs no compile-in library TU.
  unit_test_internal_level3_csrsm.cpp
  # --- csrmm merge path / nnz split grid.x extents [AISPARSE-671, 672] -------
  # Distinct anchor at the end of the list so this leaf does not conflict with
  # the sibling unit-test branches above. Drives the public rocsparse_spmm entry
  # point with handle->properties.maxGridSize[0] shrunk, so no internal
  # translation unit has to be compiled in.
  unit_test_internal_level3_csrmm_grids.cpp
  # --- Blocked-ELL SpMM grid.y clamp + column-panel stride [AISPARSE-667] ---
  # Appended at the end (distinct anchor) so this leaf does not conflict with the
  # sibling large-grid branches. Drives rocsparse_spmm through the public API;
  # no compile-in library TUs needed.
  unit_test_internal_level3_bellmm.cpp
  # --- Conversion-directory grid clamps [AISPARSE-684/685/686] --------------
  # Distinct anchor at the end of the list so this leaf does not conflict with
  # the sibling unit-test branches above. Drives public entry points plus
  # rocsparse::convert_array, whose TU is already compiled in below.
  unit_test_internal_conversion_grid_clamp.cpp
  # Default CSR SpMV algorithm selection (adaptive vs nnz-split).
  unit_test_internal_level2_csrmv_default_dispatch.cpp
  # CSR nnz-split SpMV on every granularity and launch layout [AISPARSE-1099].
  unit_test_internal_level2_csrmv_nnzsplit.cpp
)

list(APPEND ROCSPARSE_UNIT_TEST_DEVICE_SOURCES unit_test_host_conversion_spsort.cpp)

# Host building-block library translation units under test by the
# unit_test_internal_hostblocks_*.cpp files. Compiled into the device (GPU) test binary
# because their include chain (rocsparse_control.hpp -> rocsparse_common.hpp)
# requires the HIP compile mode; the routines themselves are host-pure logic.
# This is build wiring only -- NO library source changes. Subsequent leaves
# append here (append-only) so the stacked branches do not conflict.
set(ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_csrmm_default_alg.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_determine_indextype.cpp
  # --- Added for unit_test_internal_infostructs.cpp -------------------------
  # Member functions of the internal info structs are defined (non-inline) in
  # these library TUs; librocsparse hides them (CXX_VISIBILITY_PRESET "hidden"),
  # so the defining TU is compiled into this test binary. Host-pure logic; they
  # compile under -x hip only because their include chain pulls HIP intrinsics.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_numeric_boost.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgemm_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_adaptive_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_lrb_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_nnzsplit_info.cpp
  # --- Standalone-link support (self-contained on ut-infra) -----------------
  # The info-struct TUs above reference internal helpers that librocsparse
  # hides (CXX_VISIBILITY_PRESET "hidden"): error/warning_message, the
  # hip->rocsparse status mapper, the rocsparse handle/blas/debug/envariables
  # infrastructure their (de)allocation paths pull in, and the enum
  # stringifiers used for logging. Compile in the closure of defining TUs so
  # this binary links WITHOUT the sibling public-API family-leaf tests present
  # (i.e. each PR builds independently in CI). Build wiring only -- no
  # library/src changes.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_message.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_handle.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_blas.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_blas_rocblas.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_debug.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_envariables.cpp
  # Added at this leaf for unit_test_internal_common_dense_grids.cpp
  # [AISPARSE-699]: the valset_2d / scale_array / scale_2d_array /
  # axpby_array_batched template instantiations are hidden in librocsparse
  # (CXX_VISIBILITY_PRESET "hidden"), so the defining TU is compiled in.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_common.cpp
  # Added at this leaf for unit_test_internal_common_large_grids.cpp
  # [AISPARSE-700], same hidden-visibility reason. rocsparse_valset.cpp is
  # already listed above.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_singularity.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_argdescr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/auxiliary/rocsparse_error.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/auxiliary/rocsparse_auxiliary.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_mat_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_position_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_trm_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_trm_data_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_trm_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_assign_async.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_bsric0_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_bsrilu0_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_csric0_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_csrilu0_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_pivot_info_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_singular_info_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_sorted_coo2csr_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_valset.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_datatype_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_indextype_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_bsrmv_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csritsv_info.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_alg.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_csrmv_info.cpp
  # AISPARSE-654: rocsparse::conjugate is hidden in librocsparse; defining TU for
  # unit_test_internal_common_conjugate.cpp.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/common/rocsparse_conjugate.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_spgeam.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_nnz.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_numeric.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_symbolic.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_impl.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_nnz_impl.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_numeric_impl.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgeam_symbolic_impl.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_convert_array.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_convert_scalar.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcoo2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_coo2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gell2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_ell2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gbsr2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_bsr2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsc2csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsr2bsr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2bsr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_calculate_nnz.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsr2bsr_nnz.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2bsr_nnz.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsr2coo.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsr2csc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcsr2ell.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2ell_width.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2ell.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_nnz.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_sparse_to_csr_to_sparse.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_exclusive_scan.cpp
  # Added at this (extras) leaf for unit_test_internal_primitives_host_extras.cpp:
  # sort_csr_column_indices / radix_sort_pairs primitive host wrappers.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_segmented_radix_sort_keys.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_radix_sort_pairs.cpp
  # Bitmap path of csrgemm, for unit_test_internal_extra_csrgemm_bitmap.cpp.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra/rocsparse_csrgemm_bitmap.cpp
  # --------------------------------------------------------------------------
  # Added at this leaf for unit_test_internal_conversion_csr2ell_batch.cpp
  # [AISPARSE-683]: the rocsparse_Xcsr2ell_strided_batched entry points are
  # declared in no header and librocsparse hides them
  # (CXX_VISIBILITY_PRESET "hidden"), so the defining TU is compiled into this
  # binary. Build wiring only -- no library source changes.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2ell_strided_batched.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_ell2dense.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_coo2dense_aos.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_ggthr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level1/rocsparse_gthr_impl.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_identity.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_gcreate_identity_permutation.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csxsldu_compute.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2csc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csr2coo.cpp
  # csritilu0x_*_impl has no public wrapper in the itilu0 API (AISPARSE-921). The symbols
  # are hidden in librocsparse, so the defining TUs (and the x-driver TUs they
  # reference) are compiled into this test binary.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_compute.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_preprocess.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_history.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_sync.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_async.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0x_sync_fusion.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/common.cpp
  # csxsldu buffer-size and preprocess are hidden and the C wrappers are
  # garbage-collected from librocsparse (AISPARSE-921). Compile the defining TUs so the
  # column-direction and same-direction branches can run.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csxsldu_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_csxsldu_preprocess.cpp
  # rocsparse::internal_spmat_print is declared in a library-internal
  # header, called by nothing in the library and hidden in librocsparse
  # (AISPARSE-921).
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_internal_spmat_print.cpp
  # GEBSRMV row-block-dim leaf TUs for unit_test_device_lcov_level2.cpp.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_1.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_2.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_3.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_4.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_5_8.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_9_12.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_13_16.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2/rocsparse_gebsrmv_template_row_block_dim_17_inf.cpp
  # Level-3 internal SDDMM format specializations, SDDMM enum_utils::to_string,
  # and coomm_analysis_template for unit_test_device_lcov_level3.cpp.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_coo2dense.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm_coo.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm_coo_aos.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm_csc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm_csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm_ell.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_sddmm.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3/rocsparse_coomm_analysis_impl.cpp
  # Added for unit_test_device_lcov_other.cpp: hidden internal routines and
  unit_test_device_lcov_pass2_level2.cpp
  unit_test_device_lcov_pass2_level3.cpp
  unit_test_device_lcov_pass2_conv.cpp
  unit_test_device_lcov_pass2_other.cpp
  # enum_utils::to_string specializations.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/auxiliary/dnvec_copy_data/rocsparse_dnvec_copy_data.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/gtsv/rocsparse_gtsv_interleaved_batch.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_preprocess.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_async_inplace.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_async_split.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_sync_split.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0/rocsparse_csritilu0_sync_split_fusion.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_spmat.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_coo.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_csc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_csr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_ell.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_gebsr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_coo_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_csc_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_csr_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_ell_buffer_size.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/util/rocsparse_check_matrix_gebsr_buffer_size.cpp
)

# Keep f32 subnormals in convert_array, as library/CMakeLists.txt does for the library.
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion/rocsparse_convert_array.cpp PROPERTIES
  COMPILE_OPTIONS "-fno-gpu-flush-denormals-to-zero"
)

# Internal rocsparse::primitives building blocks under test. Like the host-pure
# utilities compiled into rocsparse-unit-test, these template instantiations are
# hidden in librocsparse (CXX_VISIBILITY_PRESET "hidden") and cannot be reached
# by linking roc::rocsparse, so the primitive translation units are compiled
# directly into this GPU test binary. They pull in rocprim, hence roc::rocprim
# is added to the link libraries below. (No library source changes.)
set(ROCSPARSE_UNIT_TEST_PRIMITIVE_SOURCES
  # Primitive library TUs exercised by unit_test_primitives.cpp that are not
  # already compiled into this target via ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES
  # above (exclusive_scan / segmented_radix_sort_keys / radix_sort_pairs are
  # already present there; do not re-add them or the object is defined twice).
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_inclusive_scan.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_find_max.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_find_sum.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_run_length_encode.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_radix_sort_keys.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/primitives/rocsparse_segmented_radix_sort_pairs.cpp
)

# Per-area unit-test lists. Each cmake/unit_tests_<area>.cmake appends its
# sources to ROCSPARSE_UNIT_TEST_DEVICE_SOURCES (or, for host-only translation
# units, adds them to the already created rocsparse-unit-test target), so an
# area only adds files and never edits this CMakeLists.txt. A missing area file
# is skipped (OPTIONAL), so every area can be taken on its own. This must stay
# after rocsparse-unit-test is created and before rocsparse-unit-test-device is.
foreach(_unit_test_area level2 conv precond extra host)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/unit_tests_${_unit_test_area}.cmake OPTIONAL)
endforeach()

add_executable(rocsparse-unit-test-device
  ${ROCSPARSE_UNIT_TEST_DEVICE_SOURCES}
  ${ROCSPARSE_UNIT_TEST_PRIMITIVE_SOURCES}
  ${ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES}
)

# See the note on rocsparse-unit-test above: ROCSPARSE_STATIC_DEFINE makes the
# compiled-in library TUs' ROCSPARSE_EXPORT expand to nothing, avoiding the
# Windows "dllimport cannot be applied to non-inline function definition" error
# (e.g. from library/src/auxiliary/rocsparse_auxiliary.cpp compiled in at the
# infostructs leaf and beyond). Correct on Linux too (these are definitions
# built into the executable, not symbols imported from the shared library).
target_compile_definitions(rocsparse-unit-test-device
  PRIVATE GOOGLE_TEST ROCSPARSE_STATIC_DEFINE ROCSPARSE_KEEP_INTERNAL_U16)
if(BUILD_ROCSPARSE_ILP64)
  target_compile_definitions(rocsparse-unit-test-device PRIVATE rocsparse_ILP64)
endif()
target_compile_options(rocsparse-unit-test-device PRIVATE
  -Wno-deprecated
  -Wno-unused-command-line-argument
)

# Private library headers: rocsparse_common.hpp (macros/fma) lives in
# library/src/include; the level-1 device kernels live in library/src/level1.
target_include_directories(rocsparse-unit-test-device PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level1>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level3>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/conversion>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/precond/itilu0>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/level2>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/extra>
)

# hip::device provides the HIP device-compilation flags (-x hip, --offload-arch).
# roc::rocprim supplies the rocprim headers used by the compiled-in
# library/src/primitives translation units.
target_link_libraries(rocsparse-unit-test-device PRIVATE
  GTest::gtest
  roc::rocsparse
  roc::rocprim
  hip::host
  hip::device
)

# rocsparse_blas_rocblas.cpp is compiled into this target (see
# ROCSPARSE_UNIT_TEST_DEVICE_LIB_SOURCES). When rocBLAS is present the clients
# directory defines -DROCSPARSE_WITH_ROCBLAS (clients/CMakeLists.txt), so that
# TU includes <rocblas/rocblas.h> and calls into rocBLAS. Mirror the library
# (library/CMakeLists.txt links roc::rocblas) so this test target picks up
# rocBLAS's include directories and symbols in that configuration; without it
# the compile fails with "'rocblas/rocblas.h' file not found" under the CI
# with-rocBLAS build. Test-only; no library change. When rocBLAS is absent the
# macro is undefined and the TU compiles as a stub, so no link is needed.
if(rocblas_FOUND AND TARGET roc::rocblas)
  target_link_libraries(rocsparse-unit-test-device PRIVATE roc::rocblas)
endif()

apply_omp_settings(rocsparse-unit-test-device)

set_target_properties(rocsparse-unit-test-device PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/staging"
)

# Device unit tests run in the same quick / standard / comprehensive / full
# tiers as the CPU binary. The gpu label remains so a GPU-only ctest selection
# still finds it.
add_test(NAME rocsparse-unit-test-device COMMAND rocsparse-unit-test-device)

rocsparse_install_unit_test(rocsparse-unit-test-device)

# Register each binary once in the build tree. TheRock instead selects tests
# from the installed bin/rocsparse/CTestTestfile.cmake below, where gfx1151
# requires separate entries carrying its GPU-specific label.
set(ROCSPARSE_UNIT_TEST_CI_LABELS quick standard comprehensive full)

set_tests_properties(rocsparse-unit-test PROPERTIES LABELS "${ROCSPARSE_UNIT_TEST_CI_LABELS}")
set_tests_properties(rocsparse-unit-test-device PROPERTIES LABELS "gpu;${ROCSPARSE_UNIT_TEST_CI_LABELS}")

if(ROCSPARSE_CTEST_INSTALL_FILE)
  file(APPEND "${ROCSPARSE_CTEST_INSTALL_FILE}" [=[
# rocSPARSE unit-test binaries (quick, standard, comprehensive, full).
# Installed into bin/rocsparse/ next to this file. TheRock packages that
# directory, and ctest runs from it. gfx1151 entries carry ex_gpu_gfx1151 so
# TheRock selects them with -L <tier> -L ex_gpu_gfx1151. Other GPUs exclude
# ex_gpu and run the plain entries.

add_test(rocsparse-unit-test "./rocsparse-unit-test")
set_tests_properties(rocsparse-unit-test PROPERTIES LABELS "quick;standard;comprehensive;full")

add_test(rocsparse-unit-test_gfx1151 "./rocsparse-unit-test")
set_tests_properties(rocsparse-unit-test_gfx1151 PROPERTIES LABELS "quick;standard;comprehensive;full;ex_gpu_gfx1151")

]=])
  # Windows searches System32 before PATH, so from bin/rocsparse/ the device
  # binary loads the display driver's amdhip64_7.dll instead of the one in
  # bin/. That runtime cannot load kpack-split device code, so every kernel
  # launch fails. Register the device binary on Windows only once it is
  # installed in bin/ beside the HIP runtime.
  if(NOT WIN32)
    file(APPEND "${ROCSPARSE_CTEST_INSTALL_FILE}" [=[
add_test(rocsparse-unit-test-device "./rocsparse-unit-test-device")
set_tests_properties(rocsparse-unit-test-device PROPERTIES LABELS "gpu;quick;standard;comprehensive;full")

add_test(rocsparse-unit-test-device_gfx1151 "./rocsparse-unit-test-device")
set_tests_properties(rocsparse-unit-test-device_gfx1151 PROPERTIES LABELS "gpu;quick;standard;comprehensive;full;ex_gpu_gfx1151")

]=])
  else()
    # ctest's working directory is bin/rocsparse/, so ".." is bin/.
    file(APPEND "${ROCSPARSE_CTEST_INSTALL_FILE}" [=[
set_tests_properties(
  rocsparse-unit-test
  rocsparse-unit-test_gfx1151
  PROPERTIES ENVIRONMENT_MODIFICATION
    "PATH=path_list_prepend:../../lib/rocsparse-clients/lib;PATH=path_list_prepend:../../llvm/lib;PATH=path_list_prepend:../../lib;PATH=path_list_prepend:..")

]=])
  endif()
endif()

# ---------------------------------------------------------------------------
# Code coverage: instrument the unit-test binaries so host code in the library
# sources compiled directly into them (primitives, the host side of the level-1
# translation units, indextype/datatype utils) emits LLVM profile data.
# -Xarch_host leaves the device kernels uninstrumented. Without this the
# binaries run under `make coverage` but produce no .profraw and contribute
# nothing. Matches the flags applied to the rocsparse library target.
# ---------------------------------------------------------------------------
if(BUILD_CODE_COVERAGE)
  foreach(_cov_tgt rocsparse-unit-test rocsparse-unit-test-device)
    if(TARGET ${_cov_tgt})
      # Host-only instrumentation, as for the library target. -Xarch_host keeps
      # it off the device image (AISPARSE-778). ccache < 4.12.1 drops -Xarch_*
      # arguments (ccache/ccache#1632). A dropped -Xarch_host then leaves the
      # profiles empty instead of aborting at profile dump. The launcher is
      # cleared on these targets so the flags reach clang. That clear does
      # nothing when ccache is the compiler itself
      # (CXX=/usr/lib/ccache/amdclang++).
      target_compile_options(${_cov_tgt} PRIVATE
        "SHELL:-Xarch_host -fprofile-instr-generate"
        "SHELL:-Xarch_host -fcoverage-mapping")
      target_link_options(${_cov_tgt} PRIVATE -u__llvm_profile_runtime)
      target_link_libraries(${_cov_tgt} PRIVATE ${ROCSPARSE_PROFILE_RUNTIME})
      set_property(TARGET ${_cov_tgt} PROPERTY C_COMPILER_LAUNCHER "")
      set_property(TARGET ${_cov_tgt} PROPERTY CXX_COMPILER_LAUNCHER "")
    endif()
  endforeach()
endif()
