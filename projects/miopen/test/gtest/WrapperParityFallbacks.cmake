# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Emits fallback per-architecture forwarding parity suites for any ex_gpu_<arch> declared in
# wrapper_test_categories.yaml that only targets a subset of tiers (e.g. standard only), so
# TheRock's `-L ^<tier>$ -L ^ex_gpu_<arch>$` always runs parity alongside the fast wrapper checks.
#
# Reads MIOPEN_WRAPPER_GPU_LABELS, MIOPEN_WRAPPER_PARITY_PREFIX, INSTALL_WRAPPER_TEST_FILE,
# Python3_EXECUTABLE, and when MIOPEN_NO_GPU is false, MIOPEN_WRAPPER_FALLBACK_BUILD_IN and
# MIOPEN_WRAPPER_FALLBACK_BUILD_OUT.
#
# Kept in its own file so tests can drive multi-architecture label lists directly through
# CMake's execute_process argument handling without a full MIOpen configure.
if(MIOPEN_WRAPPER_GPU_LABELS)
  # Keep --build-in/--build-out separate from --labels: placing a semicolon-separated CMake
  # list variable inside another list flattens the semicolons into separate argv tokens.
  set(_wrapper_fallback_build_args)
  if(NOT MIOPEN_NO_GPU)
    list(APPEND _wrapper_fallback_build_args
      --build-in "${MIOPEN_WRAPPER_FALLBACK_BUILD_IN}"
      --build-out "${MIOPEN_WRAPPER_FALLBACK_BUILD_OUT}"
    )
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_LIST_DIR}/forwarding_parity_gpu_labels.py"
      --emit-fallbacks
      --prefix "${MIOPEN_WRAPPER_PARITY_PREFIX}"
      --labels "${MIOPEN_WRAPPER_GPU_LABELS}"
      --install-file "${INSTALL_WRAPPER_TEST_FILE}"
      ${_wrapper_fallback_build_args}
    ERROR_VARIABLE _wrapper_fallback_error
    RESULT_VARIABLE _wrapper_fallback_result
  )
  if(NOT _wrapper_fallback_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to emit wrapper parity fallbacks: ${_wrapper_fallback_error}")
  endif()
  unset(_wrapper_fallback_build_args)
  unset(_wrapper_fallback_error)
  unset(_wrapper_fallback_result)
endif()
