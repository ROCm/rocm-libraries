# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

include_guard(DIRECTORY)

if(CMAKE_CXX_FLAGS MATCHES "(^| )--offload-compress( |$)")
  message(WARNING
    "'--offload-compress' is set before including HIP. This may "
    "cause CMake errors when including CXX depedencies."
  )
endif()

# Pick the ROCm install root into ROCM_PATH:
# 1. If 'ROCM_PATH' is set, use that.
# 2. Then try 'ROCM_ROOT' or 'HIP_PATH' on Windows.
# 3. Then try '/opt/rocm'.
#
# This mirrors how libhipcxx's cmake modules resolve their own install root.
if(NOT ROCM_PATH)
  set(ROCM_PATH "${ROCM_ROOT}")
endif()
if(NOT ROCM_PATH AND WIN32)
  set(ROCM_PATH "$ENV{HIP_PATH}")
endif()
if(NOT ROCM_PATH)
  set(ROCM_PATH "/opt/rocm")
endif()

# Hint find_package at the resolved root, the ROCM_PATH environment
# variable, HIP_DIR (a user override), and /opt/rocm as a last resort.
# Empty entries are skipped.
find_package(hip REQUIRED HINTS
  ENV ROCM_PATH
  "${ROCM_PATH}"
  "${HIP_DIR}"
  "/opt/rocm"
)
