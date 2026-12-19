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

# Stand-alone benchmark of the CPU reference FFT candidates of rocfft-test:
# FFTW against AOCL-FFTZ.  It needs neither rocFFT nor a GPU, and it is not
# part of the rocFFT build:
#
#   cmake -S . -B build -DFFTW_ROOT=<fftw prefix> -DAOCL_FFTZ_ROOT=<fftz prefix>
#   cmake --build build
#   build/reference-fft-bench --help
#
# FFTW that does not follow the <prefix>/{include,lib} layout can be given
# with FFTW_INCLUDE_DIR, FFTW_LIBRARY, FFTWF_LIBRARY, FFTW_THREADS_LIBRARY and
# FFTWF_THREADS_LIBRARY.

cmake_minimum_required( VERSION 3.18 )

if( NOT DEFINED CMAKE_CONFIGURATION_TYPES AND NOT DEFINED CMAKE_BUILD_TYPE )
  set( CMAKE_BUILD_TYPE Release CACHE STRING
    "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel." )
endif()

project( reference-fft-bench LANGUAGES C CXX )

set( CMAKE_CXX_STANDARD 17 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

# FFTW, double and single precision, with their threads libraries.  The
# pthreads flavour is preferred over the OpenMP one, so that FFTW does not
# bring a second OpenMP runtime next to the one that AOCL-FFTZ uses.
set( fftw_hints ${FFTW_ROOT} ENV FFTW_ROOT )
find_path( FFTW_INCLUDE_DIR fftw3.h HINTS ${fftw_hints} PATH_SUFFIXES include REQUIRED )
find_library( FFTW_LIBRARY fftw3 HINTS ${fftw_hints} PATH_SUFFIXES lib REQUIRED )
find_library( FFTWF_LIBRARY fftw3f HINTS ${fftw_hints} PATH_SUFFIXES lib REQUIRED )
find_library( FFTW_THREADS_LIBRARY NAMES fftw3_threads fftw3_omp
  HINTS ${fftw_hints} PATH_SUFFIXES lib REQUIRED )
find_library( FFTWF_THREADS_LIBRARY NAMES fftw3f_threads fftw3f_omp
  HINTS ${fftw_hints} PATH_SUFFIXES lib REQUIRED )

# AOCL-FFTZ, as installed by its own build system
find_package( aocl-fftz CONFIG REQUIRED
  HINTS ${AOCL_FFTZ_ROOT} ENV AOCL_FFTZ_ROOT ENV AOCL_ROOT ENV AOCLROOT )
if( TARGET aocl-fftz::aocl_fftz_static )
  set( AOCL_FFTZ_LIBRARIES aocl-fftz::aocl_fftz_static )
else()
  set( AOCL_FFTZ_LIBRARIES aocl-fftz::aocl_fftz )
endif()

find_package( Threads REQUIRED )

add_executable( reference-fft-bench reference_fft_bench.cpp )
target_include_directories( reference-fft-bench PRIVATE ${FFTW_INCLUDE_DIR} )
target_link_libraries( reference-fft-bench PRIVATE
  ${FFTW_THREADS_LIBRARY}
  ${FFTWF_THREADS_LIBRARY}
  ${FFTW_LIBRARY}
  ${FFTWF_LIBRARY}
  ${AOCL_FFTZ_LIBRARIES}
  Threads::Threads
  m
)

# an FFTW threads library that is built on OpenMP needs its runtime
if( FFTW_THREADS_LIBRARY MATCHES "_omp" OR FFTWF_THREADS_LIBRARY MATCHES "_omp" )
  find_package( OpenMP REQUIRED )
  target_link_libraries( reference-fft-bench PRIVATE OpenMP::OpenMP_CXX )
endif()

message( STATUS "FFTW include dir: ${FFTW_INCLUDE_DIR}" )
message( STATUS "FFTW libraries: ${FFTW_LIBRARY} ${FFTWF_LIBRARY} ${FFTW_THREADS_LIBRARY} ${FFTWF_THREADS_LIBRARY}" )
message( STATUS "AOCL-FFTZ: ${AOCL_FFTZ_LIBRARIES}" )
