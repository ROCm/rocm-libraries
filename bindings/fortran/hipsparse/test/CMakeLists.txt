# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# hipSPARSE Fortran binding tests: one CTest executable per test, GPU required.

# The tests are free form whatever their extension: with the Intel compilers,
# which read .f03 and .f08 as fixed form, this adds -free.
set(CMAKE_Fortran_FORMAT FREE)

# ifx/ifort skip .f03/.f08 sources unless told the language with -Tf.
if(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
  string(REPLACE "<SOURCE>" "-Tf <SOURCE>"
         CMAKE_Fortran_COMPILE_OBJECT "${CMAKE_Fortran_COMPILE_OBJECT}")
endif()

# Keep only the binding wrappers a test calls (the archive has one section per
# procedure), so a test links even when another wrapper names a C symbol the
# installed library does not export. Spelled -Wl, rather than LINKER:, which
# CMake 3.27 passes to LLVMFlang as a bare --gc-sections.
if(NOT APPLE AND NOT WIN32)
  add_link_options(-Wl,--gc-sections)
endif()

# The tests `use hip`: hip::hip_fortran comes from find_package(hip-fortran),
# built with this same compiler.
if(NOT TARGET hip::hip_fortran)
  find_package(hip-fortran QUIET)
endif()
set(_have_hip_binding TRUE)
if(NOT TARGET hip::hip_fortran)
  set(_have_hip_binding FALSE)
  message(STATUS
    "hipSPARSE: no hip::hip_fortran target, skipping the Fortran binding tests "
    "(they `use hip`). Point CMAKE_PREFIX_PATH at a ROCm whose HIP Fortran "
    "bindings were built with ${CMAKE_Fortran_COMPILER}.")
endif()

if(NOT TARGET roc::hipsparse)
  message(STATUS
    "hipSPARSE: no roc::hipsparse target, skipping the Fortran binding tests "
    "(they link libhipsparse). Point CMAKE_PREFIX_PATH at an installed ROCm.")
  return()
endif()

# f2003 tests (<name>.f03) call the C-binding interfaces; f2008 tests
# (<name>.f08) the array overloads, which exist only when
# FORTRAN_ARRAY_INTERFACES is not none. Their CTest names carry an _f2008 suffix.
function(hipsparse_fortran_add_test name std)
  if(std STREQUAL "f2008")
    set(ext "f08")
    set(suffix "_f2008")
  else()
    set(ext "f03")
    set(suffix "")
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${name}.${ext}")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "Missing test source: ${src}")
  endif()
  set(tgt hipsparse_fortran_test_${name}${suffix})
  set_source_files_properties("${src}" PROPERTIES LANGUAGE Fortran)
  add_executable(${tgt} "${src}")
  set_target_properties(${tgt} PROPERTIES LINKER_LANGUAGE Fortran)
  target_link_libraries(${tgt} PRIVATE
    hipsparse_fortran hip::hip_fortran roc::hipsparse)
  # The tests call EXIT, a GNU extension in gfortran.
  target_compile_options(${tgt} PRIVATE
    $<$<COMPILE_LANG_AND_ID:Fortran,GNU>:-std=gnu>)
  add_test(NAME hipsparse_fortran_${name}${suffix} COMMAND ${tgt})
  # Needs a GPU; a GPU-less machine can run ctest -LE gpu.
  set_tests_properties(hipsparse_fortran_${name}${suffix} PROPERTIES LABELS "gpu")
endfunction()

set(HIPSPARSE_FORTRAN_TESTS
    hipsparse_bsr_variants
    hipsparse_bsric02_bsrilu02_variants
    hipsparse_bsrsv2_bsrsm2_variants
    hipsparse_ccsr2csc
    hipsparse_ccsrgemm
    hipsparse_ccsrilu02
    hipsparse_ccsrsv2
    hipsparse_ccsrsv2_devptr
    hipsparse_cgemvi
    hipsparse_cgemvi_devptr
    hipsparse_cgthr
    hipsparse_const_vec_mat_create
    hipsparse_csctr
    hipsparse_csddmm
    hipsparse_csddmm_devptr
    hipsparse_cspmm
    hipsparse_cspmm_devptr
    hipsparse_cspmv
    hipsparse_cspmv_devptr
    hipsparse_csptrsm
    hipsparse_csptrsm_devptr
    hipsparse_csptrsv
    hipsparse_csptrsv_devptr
    hipsparse_csr_compress_variants
    hipsparse_csrcolor_variants
    hipsparse_csrgeam2_variants
    hipsparse_csrgeam_csrgemm2_variants
    hipsparse_csric02_csrilu02_variants
    hipsparse_csrmv_csrmm_variants
    hipsparse_csrsm2_bufferext_variants
    hipsparse_csru2csr_variants
    hipsparse_dcsr2csc
    hipsparse_dcsrgemm
    hipsparse_dcsrilu02
    hipsparse_dcsrilu02_boost_optional
    hipsparse_dcsrsv2
    hipsparse_dcsrsv2_devptr
    hipsparse_dense_conversion_variants
    hipsparse_descr_accessors_test
    hipsparse_descr_get
    hipsparse_descr_rocm_only_test
    hipsparse_dgemvi
    hipsparse_dgemvi_devptr
    hipsparse_dgemvi_typed
    hipsparse_dgthr
    hipsparse_dsctr
    hipsparse_dsddmm
    hipsparse_dsddmm_devptr
    hipsparse_dspmm
    hipsparse_dspmm_devptr
    hipsparse_dspmv
    hipsparse_dspmv_devptr
    hipsparse_dsptrsm
    hipsparse_dsptrsm_devptr
    hipsparse_dsptrsv
    hipsparse_dsptrsv_devptr
    hipsparse_error_strings
    hipsparse_gebsr_rocm_only_variants
    hipsparse_gebsr_variants
    hipsparse_generic_conversion_test
    hipsparse_generic_rocm_only_test
    hipsparse_gtsv2_variants
    hipsparse_hyb_variants
    hipsparse_info_create_destroy
    hipsparse_interleaved_batch_variants
    hipsparse_level1_variants
    hipsparse_pointer_mode
    hipsparse_prune_variants
    hipsparse_rocm_only_create_destroy
    hipsparse_scsrgemm
    hipsparse_scsrilu02
    hipsparse_scsrsv2
    hipsparse_scsrsv2_devptr
    hipsparse_sgemvi
    hipsparse_sgemvi_devptr
    hipsparse_sgthr
    hipsparse_sort_test
    hipsparse_spgemm_spgeam_descr
    hipsparse_spgemm_test
    hipsparse_spmat_create
    hipsparse_spvec_test
    hipsparse_ssctr
    hipsparse_ssddmm
    hipsparse_ssddmm_devptr
    hipsparse_sspmm
    hipsparse_sspmm_devptr
    hipsparse_sspmv
    hipsparse_sspmv_devptr
    hipsparse_ssptrsm
    hipsparse_ssptrsm_devptr
    hipsparse_ssptrsv
    hipsparse_ssptrsv_devptr
    hipsparse_stream
    hipsparse_version
    hipsparse_xcoo2csr
    hipsparse_xcsr2coo
    hipsparse_zcsr2csc
    hipsparse_zcsrgemm
    hipsparse_zcsrilu02
    hipsparse_zcsrsv2
    hipsparse_zcsrsv2_devptr
    hipsparse_zcsrsv2_typed
    hipsparse_zgemvi
    hipsparse_zgemvi_devptr
    hipsparse_zgthr
    hipsparse_zsctr
    hipsparse_zsddmm
    hipsparse_zsddmm_devptr
    hipsparse_zspmm
    hipsparse_zspmm_devptr
    hipsparse_zspmv
    hipsparse_zspmv_devptr
    hipsparse_zsptrsm
    hipsparse_zsptrsm_devptr
    hipsparse_zsptrsv
    hipsparse_zsptrsv_devptr)

set(HIPSPARSE_FORTRAN_F2008_TESTS
    hipsparse_ccsr2csc
    hipsparse_ccsrgemm
    hipsparse_ccsrilu02
    hipsparse_ccsrsv2
    hipsparse_cgemvi
    hipsparse_cgthr
    hipsparse_csctr
    hipsparse_csddmm
    hipsparse_cspmm
    hipsparse_cspmv
    hipsparse_csptrsm
    hipsparse_csptrsv
    hipsparse_dcsr2csc
    hipsparse_dcsrcolor_reordering_devptr
    hipsparse_dcsrgemm
    hipsparse_dcsrilu02
    hipsparse_dcsrsv2
    hipsparse_descr_get
    hipsparse_dgemvi
    hipsparse_dgthr
    hipsparse_dsctr
    hipsparse_dsddmm
    hipsparse_dspmm
    hipsparse_dspmv
    hipsparse_dsptrsm
    hipsparse_dsptrsv
    hipsparse_pointer_mode
    hipsparse_scsr2csc
    hipsparse_scsrcolor_fraction_host
    hipsparse_scsrgemm
    hipsparse_scsrilu02
    hipsparse_scsrsv2
    hipsparse_sgemvi
    hipsparse_sgthr
    hipsparse_sgtsv
    hipsparse_size_query_scalars
    hipsparse_ssctr
    hipsparse_ssddmm
    hipsparse_sspmm
    hipsparse_sspmv
    hipsparse_ssptrsm
    hipsparse_ssptrsv
    hipsparse_version
    hipsparse_xcoo2csr
    hipsparse_xcsr2coo
    hipsparse_zcsr2csc
    hipsparse_zcsrgemm
    hipsparse_zcsrilu02
    hipsparse_zcsrsv2
    hipsparse_zgemvi
    hipsparse_zgthr
    hipsparse_zsctr
    hipsparse_zsddmm
    hipsparse_zspmm
    hipsparse_zspmv
    hipsparse_zsptrsm
    hipsparse_zsptrsv)

if(_have_hip_binding)
  foreach(_t IN LISTS HIPSPARSE_FORTRAN_TESTS)
    hipsparse_fortran_add_test(${_t} f2003)
  endforeach()
  if(NOT FORTRAN_ARRAY_INTERFACES STREQUAL "none")
    foreach(_t IN LISTS HIPSPARSE_FORTRAN_F2008_TESTS)
      hipsparse_fortran_add_test(${_t} f2008)
    endforeach()
  endif()
endif()

# Installed tests: the executables go to bin/, and a CTestTestfile.cmake with
# the same tests and properties to bin/hipsparse-fortran/, for ctest --test-dir.
include(GNUInstallDirs)
get_property(_hipsparse_fortran_tests DIRECTORY PROPERTY TESTS)
if(_hipsparse_fortran_tests)
  set(_ctest "${CMAKE_CURRENT_BINARY_DIR}/install-CTestTestfile.cmake")
  file(WRITE "${_ctest}" "")
  foreach(_test IN LISTS _hipsparse_fortran_tests)
    string(REPLACE "_fortran_" "_fortran_test_" _target "${_test}")
    install(TARGETS ${_target} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT tests)
    file(APPEND "${_ctest}" "add_test(${_test} \"../${_target}\")\n")
    foreach(_prop LABELS SKIP_RETURN_CODE ENVIRONMENT PASS_REGULAR_EXPRESSION FAIL_REGULAR_EXPRESSION)
      get_test_property(${_test} ${_prop} _value)
      if(_value)
        file(APPEND "${_ctest}" "set_tests_properties(${_test} PROPERTIES ${_prop} [=[${_value}]=])\n")
      endif()
    endforeach()
  endforeach()
  install(
    FILES "${_ctest}"
    DESTINATION "${CMAKE_INSTALL_BINDIR}/hipsparse-fortran"
    COMPONENT tests
    RENAME CTestTestfile.cmake
  )
endif()
