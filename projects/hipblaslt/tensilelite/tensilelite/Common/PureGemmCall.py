# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Client-side call modes for the BenchmarkFinalParameters ``PureGemmCall`` sweep.

Each mode reruns the same kernels with these ClientParameters.ini overrides, so a test can cover the
host pure-gemm bit (``ContractionSolution::pureGemmCall``) on a fused kernel: ``Epilogue`` keeps the
ini as written; ``Pure`` calls it as a plain GEMM (bias and ScaleAlphaVec null, activation none,
beta 0, so the host sets the bit); ``PureBetaOne`` is the same with beta 1 (bit clear).
"""

_PURE_CALL = {"use-bias": "0", "use-scaleAlphaVec": "0", "activation-enum-args": "None"}

PureGemmCallModes = {
    "Epilogue": {},
    "Pure": dict(_PURE_CALL, **{"init-beta": "Zero"}),
    "PureBetaOne": dict(_PURE_CALL, **{"init-beta": "One"}),
}
