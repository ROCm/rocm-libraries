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

# A configuration error must return 1, not abort in a library assertion.
function(check_invalid expected)
  execute_process(
    COMMAND "${BENCH}" --iterative-solver gmres --preconditioner "${PRECONDITIONER}" ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output
  )
  if(NOT result STREQUAL "1" OR NOT output MATCHES "${expected}")
    message(FATAL_ERROR "Expected exit 1 and '${expected}' for ${ARGN}, got ${result}:\n${output}")
  endif()
endfunction()

if(PRECONDITIONER STREQUAL "chebyshev")
  # -I gives a zero upper bound. For 1e-308 I both bounds are positive but c overflows.
  foreach(diag IN ITEMS -1 1e-308)
    set(matrix "${CMAKE_CURRENT_BINARY_DIR}/diagonal_${diag}.mtx")
    file(WRITE "${matrix}" "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 ${diag}\n2 2 ${diag}\n")
    check_invalid("Invalid Chebyshev bounds" --matrix file --matrix-filename "${matrix}")
  endforeach()
elseif(PRECONDITIONER STREQUAL "MCGS")
  check_invalid("--mcgs-relax must be strictly between 0 and 2" --matrix laplacian --ndim 4 --mcgs-relax 0)
else()
  message(FATAL_ERROR "Unknown preconditioner: ${PRECONDITIONER}")
endif()
