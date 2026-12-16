# ########################################################################
# Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

# Optional: CTest test categorization when building in rocm-libraries with shared/ctest.
# Skipped when shared/ is not present (e.g. standalone rocalution or sparse checkout in CI).
if(DEFINED ROCM_LIBRARIES_ROOT AND EXISTS "${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
  include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
  set(ROCALUTION_HAS_CTEST_CATEGORIES ON)
endif()

# Find google test and its dependencies
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  if(IS_DIRECTORY "${FETCHCONTENT_SOURCE_DIR_GOOGLETEST}")
    message(STATUS "GoogleTest not found. Building it from ${FETCHCONTENT_SOURCE_DIR_GOOGLETEST}")
  elseif(ALLOW_FETCH_DEPS)
    message(STATUS "GoogleTest not found. Fetching googletest because ALLOW_FETCH_DEPS is ON")
  else()
    message(FATAL_ERROR "GoogleTest not found. Install it, for example the libgtest-dev or gtest-devel package, "
                        "and point CMAKE_PREFIX_PATH at its install prefix if needed, set "
                        "FETCHCONTENT_SOURCE_DIR_GOOGLETEST to a googletest source tree, or configure with "
                        "-DALLOW_FETCH_DEPS=ON to download it.")
  endif()

  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59 # v1.15.2
  )

  # The installed rocalution-test must not depend on a libgtest that no package ships
  set(ROCALUTION_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF)
  set(INSTALL_GTEST OFF)
  set(BUILD_GMOCK OFF)
  set(gtest_force_shared_crt ON)

  if(COMMAND rocm_check_toolchain_var)
    # No-op ROCMChecks callback while googletest sets compiler flag variables, which ROCMChecks reports, or rejects
    # with ROCM_ERROR_TOOLCHAIN_VAR
    function(rocm_check_toolchain_var)
    endfunction()
  endif()
  FetchContent_MakeAvailable(googletest)
  if(COMMAND rocm_check_toolchain_var)
    # Re-including ROCMChecks restores the callback; with these OFF it does not register its watches a second time,
    # and its ROCMCHECKS_* environment overrides would turn them back on
    set(ROCALUTION_WARN_TOOLCHAIN_VAR ${ROCM_WARN_TOOLCHAIN_VAR})
    set(ROCALUTION_ERROR_TOOLCHAIN_VAR ${ROCM_ERROR_TOOLCHAIN_VAR})
    set(ROCM_WARN_TOOLCHAIN_VAR OFF)
    set(ROCM_ERROR_TOOLCHAIN_VAR OFF)
    foreach(rocmchecks_option ROCMCHECKS_WARN_TOOLCHAIN_VAR ROCMCHECKS_ERROR_TOOLCHAIN_VAR)
      if(DEFINED ENV{${rocmchecks_option}})
        set(ROCALUTION_SAVED_${rocmchecks_option} "$ENV{${rocmchecks_option}}")
        unset(ENV{${rocmchecks_option}})
      endif()
    endforeach()
    include(ROCMChecks)
    foreach(rocmchecks_option ROCMCHECKS_WARN_TOOLCHAIN_VAR ROCMCHECKS_ERROR_TOOLCHAIN_VAR)
      if(DEFINED ROCALUTION_SAVED_${rocmchecks_option})
        set(ENV{${rocmchecks_option}} "${ROCALUTION_SAVED_${rocmchecks_option}}")
      endif()
    endforeach()
    set(ROCM_WARN_TOOLCHAIN_VAR ${ROCALUTION_WARN_TOOLCHAIN_VAR})
    set(ROCM_ERROR_TOOLCHAIN_VAR ${ROCALUTION_ERROR_TOOLCHAIN_VAR})
  endif()
  set(BUILD_SHARED_LIBS ${ROCALUTION_BUILD_SHARED_LIBS})

  if(NOT TARGET gtest)
    message(FATAL_ERROR "${googletest_SOURCE_DIR} does not provide the gtest target. Set "
                        "FETCHCONTENT_SOURCE_DIR_GOOGLETEST to the top level of a googletest source tree.")
  endif()

  set_property(DIRECTORY ${googletest_SOURCE_DIR} PROPERTY EXCLUDE_FROM_ALL ON)
  get_target_property(GTEST_INCLUDE_DIRS gtest INTERFACE_INCLUDE_DIRECTORIES)
  set_target_properties(gtest PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${GTEST_INCLUDE_DIRS}")
endif()
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Non MPI tests
set(ROCALUTION_TEST_SOURCES
  rocalution_host_gtest_main.cpp
# Direct solvers
  test_qr.cpp
  test_lu.cpp
  test_inversion.cpp
# Krylov solvers
  test_backend.cpp
  test_bicgstab.cpp
  test_bicgstabl.cpp
  test_cg.cpp
  test_cr.cpp
  test_fcg.cpp
  test_fgmres.cpp
  test_gmres.cpp
  test_idr.cpp
  test_qmrcgstab.cpp
# AMG
  test_hybrid_amg.cpp
  test_pairwise_amg.cpp
  test_ruge_stueben_amg.cpp
  test_rsamg_extpi_host_fallback.cpp
  test_saamg.cpp
  test_saamg_host_fallback.cpp
  test_uaamg.cpp
# Other tests
  test_preconditioner.cpp
  test_itersolver.cpp
  test_chebyshev.cpp
  test_mixed_precision.cpp
)

if(NOT WIN32)
# Local structures - not built on Windows, where local_vector_amax_ties has not been run yet
  list(APPEND ROCALUTION_TEST_SOURCES
    test_local_vector.cpp
  )
endif()

# MPI tests
if(SUPPORT_MPI)
  list(APPEND ROCALUTION_TEST_SOURCES
    test_global_amg.cpp
    test_global_matrix.cpp
# test_global_stencil.cpp
    test_global_vector.cpp
    test_parallel_manager.cpp
  )
endif()

# Common
list(APPEND ROCALUTION_TEST_SOURCES
  ../include/random.cpp
)

add_executable(rocalution-test ${ROCALUTION_TEST_SOURCES} ${ROCALUTION_CLIENTS_COMMON})

# Google test
target_compile_definitions(rocalution-test PRIVATE GOOGLE_TEST)
target_link_libraries(rocalution-test PRIVATE GTest::gtest Threads::Threads)

# Include common client headers
target_include_directories(rocalution-test PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>)

# Link rocALUTION library
target_link_libraries(rocalution-test PRIVATE roc::rocalution)

if(SUPPORT_MPI)
  if(TARGET rocalution_objects)
    set(ROCALUTION_TEST_HAS_COMPLEX "${BUILD_SUPPORT_COMPLEX}")
  else()
    # The clients-only build option need not match the installed library. Link
    # against its explicit instantiation without running the probe or starting MPI.
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    function(rocalution_check_installed_complex)
      cmake_reset_check_state()
      set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
      set(CMAKE_REQUIRED_LIBRARIES roc::rocalution)
      unset(ROCALUTION_TEST_HAS_COMPLEX CACHE)
      check_cxx_source_compiles([[
        #include <complex>
        #include <rocalution/rocalution.hpp>
        int main()
        {
            rocalution::GlobalVector<std::complex<double>> v;
        }
      ]] ROCALUTION_TEST_HAS_COMPLEX)
    endfunction()
    rocalution_check_installed_complex()
  endif()
  if(ROCALUTION_TEST_HAS_COMPLEX)
    target_compile_definitions(rocalution-test PRIVATE SUPPORT_COMPLEX)
  endif()
endif()

# The OpenMP state checks in test_backend.cpp and test_local_vector.cpp need the OpenMP
# runtime of the library. Only these sources are compiled with OpenMP: the pragma in
# gen_3d_laplacian() (utility.hpp) is not thread-safe, and neither source instantiates it.
# An OpenMP toolchain is not enough: TheRock's Linux library is built without OpenMP, and
# compiling the test with it then observes the test's own ICVs.
if(SUPPORT_OMP AND TARGET OpenMP::OpenMP_CXX)
  separate_arguments(ROCALUTION_TEST_OMP_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
  get_target_property(ROCALUTION_TEST_OMP_LIBS OpenMP::OpenMP_CXX INTERFACE_LINK_LIBRARIES)
  set_source_files_properties(test_backend.cpp test_local_vector.cpp
    PROPERTIES COMPILE_OPTIONS "${ROCALUTION_TEST_OMP_FLAGS}")
  if(ROCALUTION_TEST_OMP_LIBS)
    target_link_libraries(rocalution-test PRIVATE ${ROCALUTION_TEST_OMP_LIBS})
  endif()
endif()

if(NOT TARGET rocalution)
  set_target_properties(rocalution-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/staging")
else()
  set_target_properties(rocalution-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/clients/staging")
endif()

rocm_install(TARGETS rocalution-test COMPONENT tests)

# ---------------------------------------------------------------------------
# CTest categorization via test_categories.yaml
# Only active when building in the full rocm-libraries tree (ROCM_LIBRARIES_ROOT
# is defined and shared/ctest/TestCategories.cmake exists).
#
# rocALUTION does not use GTest category prefixes; all categories use "*" as
# the test pattern. Test subset selection is done via environment variables
# set below after the YAML-driven suites are generated:
#
#   quick / ffm-quick / ffm-full  -> ROCALUTION_EMULATION_SMOKE=1
#   standard                      -> ROCALUTION_EMULATION_REGRESSION=1
#   comprehensive                 -> ROCALUTION_EMULATION_EXTENDED=1
#   full                          -> (no env var — full parameter sweep)
# ---------------------------------------------------------------------------
set(ROCALUTION_CTEST_INSTALL_FILE "")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml")
  if(ROCALUTION_HAS_CTEST_CATEGORIES)
    enable_testing()
    message(STATUS "rocALUTION: YAML-based test categorization")

    # Determine staging directory (mirrors the binary output path above)
    if(NOT TARGET rocalution)
      set(ROCALUTION_STAGING_DIR "${PROJECT_BINARY_DIR}/staging")
    else()
      set(ROCALUTION_STAGING_DIR "${PROJECT_BINARY_DIR}/clients/staging")
    endif()

    file(MAKE_DIRECTORY "${ROCALUTION_STAGING_DIR}")

    # Install-time CTestTestfile for TheRock
    set(ROCALUTION_CTEST_INSTALL_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_CTestTestfile.cmake")
    file(WRITE "${ROCALUTION_CTEST_INSTALL_FILE}"
[=[
# This is a test file generated by rocALUTION for install time.
# Tests are defined with relative paths to work in the installed location.
]=]
    )

    apply_test_category_labels(
      rocalution-test
      "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
      "${ROCALUTION_STAGING_DIR}"
      "${ROCALUTION_CTEST_INSTALL_FILE}"
    )

    # Set per-suite ROCALUTION_EMULATION_* env vars.
    # The YAML uses test_patterns: ["*"] for most suites; the env var drives
    # which parameter sets actually execute inside the test binary.
    # ffm-quick and ffm-full use an explicit GTest filter (single CG test) instead,
    # so they do not need an emulation env var.
    # We also append these to the install-time file because the Python parser
    # that generates it has no knowledge of our post-hoc set_tests_properties().
    if(TEST rocalution-test_quick_suite)
      set_tests_properties(rocalution-test_quick_suite PROPERTIES
        ENVIRONMENT "ROCALUTION_EMULATION_SMOKE=1"
      )
      if(ROCALUTION_CTEST_INSTALL_FILE)
        file(APPEND "${ROCALUTION_CTEST_INSTALL_FILE}"
          "set_tests_properties(rocalution-test_quick_suite PROPERTIES ENVIRONMENT \"ROCALUTION_EMULATION_SMOKE=1\")\n"
        )
      endif()
    endif()

    if(TEST rocalution-test_standard_suite)
      set_tests_properties(rocalution-test_standard_suite PROPERTIES
        ENVIRONMENT "ROCALUTION_EMULATION_REGRESSION=1"
      )
      if(ROCALUTION_CTEST_INSTALL_FILE)
        file(APPEND "${ROCALUTION_CTEST_INSTALL_FILE}"
          "set_tests_properties(rocalution-test_standard_suite PROPERTIES ENVIRONMENT \"ROCALUTION_EMULATION_REGRESSION=1\")\n"
        )
      endif()
    endif()

    if(TEST rocalution-test_comprehensive_suite)
      set_tests_properties(rocalution-test_comprehensive_suite PROPERTIES
        ENVIRONMENT "ROCALUTION_EMULATION_EXTENDED=1"
      )
      if(ROCALUTION_CTEST_INSTALL_FILE)
        file(APPEND "${ROCALUTION_CTEST_INSTALL_FILE}"
          "set_tests_properties(rocalution-test_comprehensive_suite PROPERTIES ENVIRONMENT \"ROCALUTION_EMULATION_EXTENDED=1\")\n"
        )
      endif()
    endif()
    # rocalution-test_full_suite intentionally has no env var (runs everything).

  else()
    message(STATUS "rocALUTION: shared/ctest not found (e.g. standalone checkout), skipping CTest categories")
    # Fall back to a single unlabelled CTest entry
    add_test(rocalution-test rocalution-test)
  endif()
else()
  message(STATUS "rocALUTION: No test_categories.yaml (CTest categories not used)")
  add_test(rocalution-test rocalution-test)
endif()

# Multi-rank tests skip themselves unless they are started on exactly 2 ranks
if(SUPPORT_MPI AND MPIEXEC_EXECUTABLE)
  set(ROCALUTION_MPI_NP2_FILTER "--gtest_filter=global_amg/*:global_matrix/*")
  set(ROCALUTION_MPI_NP2_LABELS "standard;pr;comprehensive;nightly;full;weekly")
  set(ROCALUTION_MPI_NP2_TIMEOUT 1800)

  add_test(NAME rocalution-test-mpi-np2
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rocalution-test> ${MPIEXEC_POSTFLAGS}
                   ${ROCALUTION_MPI_NP2_FILTER})
  set_tests_properties(rocalution-test-mpi-np2 PROPERTIES
    LABELS "${ROCALUTION_MPI_NP2_LABELS}"
    TIMEOUT ${ROCALUTION_MPI_NP2_TIMEOUT}
    PROCESSORS 2
  )

  # apply_test_category_labels() only writes its own suites to the install-time file. Paths
  # there are relative to bin/rocalution/, where the file is installed.
  if(ROCALUTION_CTEST_INSTALL_FILE)
    set(ROCALUTION_MPI_NP2_INSTALL_COMMAND "")
    foreach(arg IN ITEMS ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         ../rocalution-test ${MPIEXEC_POSTFLAGS} ${ROCALUTION_MPI_NP2_FILTER})
      string(APPEND ROCALUTION_MPI_NP2_INSTALL_COMMAND " [[${arg}]]")
    endforeach()

    file(APPEND "${ROCALUTION_CTEST_INSTALL_FILE}"
      "add_test(rocalution-test-mpi-np2${ROCALUTION_MPI_NP2_INSTALL_COMMAND})\n"
      "set_tests_properties(rocalution-test-mpi-np2 PROPERTIES LABELS \"${ROCALUTION_MPI_NP2_LABELS}\" TIMEOUT ${ROCALUTION_MPI_NP2_TIMEOUT} PROCESSORS 2)\n"
    )
  endif()
endif()

# clients/unittests appends the unit-test binaries to this file
set(ROCALUTION_CTEST_INSTALL_FILE "${ROCALUTION_CTEST_INSTALL_FILE}" PARENT_SCOPE)

# Install CTestTestfile.cmake to bin/rocalution/ for TheRock
if(ROCALUTION_CTEST_INSTALL_FILE)
  rocm_install(
    FILES "${ROCALUTION_CTEST_INSTALL_FILE}"
    DESTINATION "${CMAKE_INSTALL_BINDIR}/rocalution"
    COMPONENT tests
    RENAME "CTestTestfile.cmake"
  )
endif()

if(WIN32)
  # for now adding in all .dll as dependency chain is not cmake based on win32
  file(GLOB third_party_dlls
    LIST_DIRECTORIES OFF
    CONFIGURE_DEPENDS
    ${HIP_DIR}/bin/*.dll
    ${HIP_DIR}/bin/hipinfo.exe
    ${CMAKE_SOURCE_DIR}/rtest.*
    $ENV{rocsparse_DIR}/bin/*.dll
    $ENV{rocrand_DIR}/bin/*.dll
    $ENV{rocblas_DIR}/bin/*.dll
    C:/Windows/System32/libomp140*.dll
  )
  foreach(file_i ${third_party_dlls})
    add_custom_command(TARGET rocalution-test POST_BUILD COMMAND ${CMAKE_COMMAND} ARGS -E copy ${file_i} ${PROJECT_BINARY_DIR}/staging/ COMMENT "Copying ${file_i} to staging")
  endforeach(file_i)
endif()
