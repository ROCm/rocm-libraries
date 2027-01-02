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

# Patches the AOCL-FFTZ sources that the tests build (see aocl-fftz.cmake):
#
#   cmake -DFFTZ_SOURCE_DIR=<AOCL-FFTZ source tree> -P aocl-fftz-patch.cmake
#
# AOCL-FFTZ 6.0.0 has a mistyped constant in some of its vectorized radix-15
# real kernels: sqrt(3)/2 * sin(pi/5) is written 0.50903696045256... instead
# of 0.50903696045512..., as it is in the other kernels.  That limits the
# accuracy of double-precision real forward transforms to about 1e-12 when
# their last length is a multiple of 15 (every odd multiple from 45 up, and
# some others), which is not accurate enough for a reference FFT.
#
# This is a no-op for sources that do not have the mistyped constant.

if( NOT FFTZ_SOURCE_DIR OR NOT IS_DIRECTORY "${FFTZ_SOURCE_DIR}/core/kernels/dft" )
  message( FATAL_ERROR "FFTZ_SOURCE_DIR must be set to an AOCL-FFTZ source tree" )
endif()

set( mistyped_constant "0.50903696045256706468" )
set( correct_constant "0.50903696045512706468" )

file( GLOB_RECURSE radix15_real_kernels
  "${FFTZ_SOURCE_DIR}/core/kernels/dft/r2hc/rfft15*.c"
  "${FFTZ_SOURCE_DIR}/core/kernels/dft/r2hc_fused/rfft15*.c" )

foreach( kernel ${radix15_real_kernels} )
  file( READ "${kernel}" contents )
  string( FIND "${contents}" "${mistyped_constant}" position )
  if( NOT position EQUAL -1 )
    string( REPLACE "${mistyped_constant}" "${correct_constant}" contents "${contents}" )
    file( WRITE "${kernel}" "${contents}" )
    message( STATUS "AOCL-FFTZ: corrected radix-15 constant in ${kernel}" )
  endif()
endforeach()
