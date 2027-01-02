# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc_run: descriptor-driven launch, check and time of one jitkc variant (`jitkc-tools run`).

Layers (each importable on its own; a future `jitkc` Python package would sit on top):
  capi     ctypes over libjitkc (no GPU)
  spec     per-kernel run specs: tensor shapes, derived params, CPU / torch reference (<name>.run.py beside the descriptor)
  oracle   the tolerance policy (the kernel's <kernel>.test.json, then kb/policy/tolerances.json) and ErrorBudget
  fusion   a NumPy interpreter of jitkc.fusion/v0 chains, for references of fused variants
  hip      ctypes over the HIP runtime (only imported after validation)
  runner   plan -> validate -> compile -> [GPU lock] -> run -> check -> time -> JSON record
"""
