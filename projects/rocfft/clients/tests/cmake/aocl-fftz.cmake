# #############################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# #############################################################################

# Provides AOCL-FFTZ (https://github.com/amd/aocl-fftz, BSD-3-Clause) to the
# test clients, as a CPU reference FFT library.
#
# An installed AOCL-FFTZ is looked for, unless BUILD_FFTZ is set.  If it is not
# found (or if BUILD_FFTZ is set), AOCL-FFTZ is downloaded, patched and built.
#
# NOTE: AOCL-FFTZ 6.0.0 has a defect that limits the accuracy of some
# double-precision real transforms (see aocl-fftz-patch.cmake).  The tests
# refuse to run with an installed AOCL-FFTZ that has it: prefer BUILD_FFTZ
# until a release of AOCL-FFTZ fixes it.
#
# Input variables:
#   AOCL_FFTZ_ROOT - (optional) prefix of an installed AOCL-FFTZ
#
# Output variables:
#   AOCL_FFTZ_LIBRARIES - what to link against (carries the include directories)
#   AOCL_FFTZ_DEPENDS   - targets that must be built first, if any

option( BUILD_FFTZ "Download and build AOCL-FFTZ" OFF )

set( AOCL_FFTZ_LIBRARIES "" )
set( AOCL_FFTZ_DEPENDS "" )

# AOCL-FFTZ is a C library: its exported targets may refer to OpenMP::OpenMP_C,
# and we need a C compiler to build it.
enable_language( C )

# look for installed AOCL-FFTZ if we weren't asked to build it
if( NOT BUILD_FFTZ )
  # AOCL-FFTZ installs a CMake package, with a shared or a static library
  # target (or both).
  find_package( aocl-fftz CONFIG QUIET
    HINTS ${AOCL_FFTZ_ROOT} ENV AOCL_FFTZ_ROOT ENV AOCL_ROOT ENV AOCLROOT )
  if( TARGET aocl-fftz::aocl_fftz )
    set( AOCL_FFTZ_LIBRARIES aocl-fftz::aocl_fftz )
  elseif( TARGET aocl-fftz::aocl_fftz_static )
    set( AOCL_FFTZ_LIBRARIES aocl-fftz::aocl_fftz_static )
  else()
    # fall back to looking for the header and the library
    find_path( AOCL_FFTZ_INCLUDE_DIR aoclfftz.h
      HINTS ${AOCL_FFTZ_ROOT} ENV AOCL_FFTZ_ROOT ENV AOCL_ROOT ENV AOCLROOT
      PATH_SUFFIXES include )
    find_library( AOCL_FFTZ_LIBRARY aocl_fftz
      HINTS ${AOCL_FFTZ_ROOT} ENV AOCL_FFTZ_ROOT ENV AOCL_ROOT ENV AOCLROOT
      PATH_SUFFIXES lib )
    if( AOCL_FFTZ_INCLUDE_DIR AND AOCL_FFTZ_LIBRARY )
      add_library( aocl_fftz_reference UNKNOWN IMPORTED )
      set_target_properties( aocl_fftz_reference PROPERTIES
        IMPORTED_LOCATION "${AOCL_FFTZ_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${AOCL_FFTZ_INCLUDE_DIR}" )
      set( AOCL_FFTZ_LIBRARIES aocl_fftz_reference )
    endif()
  endif()
  if( AOCL_FFTZ_LIBRARIES )
    message( STATUS "AOCL-FFTZ found: ${AOCL_FFTZ_LIBRARIES}" )
  else()
    message( STATUS "AOCL-FFTZ not found: it will be downloaded and built" )
  endif()
endif()

# also try to build AOCL-FFTZ if AOCL-FFTZ isn't present
if( NOT AOCL_FFTZ_LIBRARIES )
  if( WIN32 )
    message( FATAL_ERROR
      "Building AOCL-FFTZ as part of the tests is not supported on Windows. "
      "Install AOCL-FFTZ and set AOCL_FFTZ_ROOT, or use FFTW as reference FFT." )
  endif()

  include( ExternalProject )

  set( FFTZ_SRC_URL https://github.com/amd/aocl-fftz/archive/refs/tags/6.0.0.tar.gz
    CACHE STRING "Location of AOCL-FFTZ source code (URL of an archive, or path to a source directory)" )
  set( FFTZ_SRC_SHA256 09861bf1973b6b0c477d37e47775745a09a3bd4a4e016109add11a0646ec2914
    CACHE STRING "SHA256 hash of AOCL-FFTZ source code archive (empty to skip verification, e.g. for a source directory)" )
  if( FFTZ_SRC_SHA256 )
    set( FFTZ_SRC_URL_HASH URL_HASH SHA256=${FFTZ_SRC_SHA256} )
  else()
    set( FFTZ_SRC_URL_HASH "" )
  endif()

  set( FFTZ_SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/src/aocl-fftz )
  set( FFTZ_INSTALL_DIR ${CMAKE_CURRENT_BINARY_DIR}/aocl-fftz )
  set( FFTZ_STATIC_LIBRARY
    ${FFTZ_INSTALL_DIR}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}aocl_fftz${CMAKE_STATIC_LIBRARY_SUFFIX} )

  # AOCL-FFTZ is built as a static library with the compilers used for the
  # tests, so that it is not needed at run time.
  #
  # - It is built without multi-threading, as the tests only use it
  #   single-threaded (see reference_fft_init_threads in fftz_transform.h).
  # - Its sources are patched for a defect that affects its accuracy (see
  #   aocl-fftz-patch.cmake).
  # - Strict warnings (-Werror) are disabled, as they are meant for the
  #   developers of AOCL-FFTZ and their supported compiler versions.
  ExternalProject_Add( aocl_fftz_external
                       URL ${FFTZ_SRC_URL}
                       ${FFTZ_SRC_URL_HASH}
                       SOURCE_DIR ${FFTZ_SOURCE_DIR}
                       PREFIX ${CMAKE_CURRENT_BINARY_DIR}
                       PATCH_COMMAND ${CMAKE_COMMAND}
                         -DFFTZ_SOURCE_DIR=${FFTZ_SOURCE_DIR}
                         -P ${CMAKE_CURRENT_LIST_DIR}/aocl-fftz-patch.cmake
                       CMAKE_ARGS
                         -DCMAKE_BUILD_TYPE=Release
                         -DCMAKE_INSTALL_PREFIX=${FFTZ_INSTALL_DIR}
                         -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                         -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                         -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
                         -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
                         -DBUILD_STATIC_LIBS=ON
                         -DENABLE_STRICT_WARNINGS=OFF
                         -DENABLE_MULTI_THREADING=OFF
                       BUILD_BYPRODUCTS ${FFTZ_STATIC_LIBRARY} )

  # the include directory of an imported target must exist at configure time
  file( MAKE_DIRECTORY ${FFTZ_INSTALL_DIR}/include )

  add_library( aocl_fftz_reference STATIC IMPORTED )
  set_target_properties( aocl_fftz_reference PROPERTIES
    IMPORTED_LOCATION "${FFTZ_STATIC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${FFTZ_INSTALL_DIR}/include" )
  # dependency of the static library
  target_link_libraries( aocl_fftz_reference INTERFACE m )
  add_dependencies( aocl_fftz_reference aocl_fftz_external )

  set( AOCL_FFTZ_LIBRARIES aocl_fftz_reference )
  set( AOCL_FFTZ_DEPENDS aocl_fftz_external )
endif()
