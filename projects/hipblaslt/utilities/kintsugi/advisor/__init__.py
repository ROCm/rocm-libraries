# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Find, rank and package kernels for a GEMM described by a person or an agent.

The advisor answers three requests on top of the Kintsugi planners.

- ``optimize`` with ``mode="gpu"`` times every installed kernel for the requested sizes with
  hipblaslt-bench, then measures the runtime edits the optimization graph ranks first.
- ``optimize`` with ``mode="analytical"`` chooses one kernel per size with an analytical model
  on the CPU and writes an Equality logic YAML that TensileLite's own loader accepts.
- ``build_library`` chooses a greedy covering set of kernels (not a proven minimum) that aims
  to keep every size the candidate kernels reach within a target fraction of the best kernel,
  and writes it as an Origami (``Prediction``) logic YAML, within a time budget.

Nothing here runs on a GPU outside mode ``gpu``, and never when the request rules a GPU out.
"""
