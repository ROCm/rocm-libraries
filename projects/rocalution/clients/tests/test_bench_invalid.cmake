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

if(PRECONDITIONER STREQUAL "chebyshev")
  # Gershgorin returns an upper bound of zero for -I.
  set(matrix "${CMAKE_CURRENT_BINARY_DIR}/negative_identity.mtx")
  file(WRITE "${matrix}" "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 -1\n2 2 -1\n")
  set(args --matrix file --matrix-filename "${matrix}")
  set(expected "Invalid Chebyshev bounds")
elseif(PRECONDITIONER STREQUAL "MCGS")
  set(args --matrix laplacian --ndim 4 --mcgs-relax 0)
  set(expected "--mcgs-relax must be strictly between 0 and 2")
endif()

# A configuration error must return 1, not abort in a library assertion.
execute_process(
  COMMAND "${BENCH}" --iterative-solver gmres --preconditioner "${PRECONDITIONER}" ${args}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE output
)
if(NOT result STREQUAL "1" OR NOT output MATCHES "${expected}")
  message(FATAL_ERROR "Expected exit 1 and '${expected}', got ${result}:\n${output}")
endif()
