# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run files beside descriptors (<kernel>.run.py), for kernels whose operation is not in the library.

A kernel's descriptor names its operation ("op") and binds its params to the operation's roles; the operation (roles,
tensors, references, tolerance classes, problems) lives once in the library, ops/<name>.json (jitkc_run/ops.py has the
format). A run file is for what the library does not have:

- An operation not in the library: OPERATION = {the ops/<name>.json fields} and the reference functions it names.
  The descriptor's "op" names it.
- A kernel without "op" (a kernel run spec): the operation is the kernel itself, over the kernel's own names. Every
  field is optional except TENSORS (one shape per pointer param); expressions are over the problem params, the knob
  values and earlier DERIVED names (jitkc_run.expr):

    OP        = "dot"                      tolerance class (kb/policy/tolerances.json) of every output
    OUTPUTS   = {"o": "attention", "lse": "lse"}   per-output class; also selects the outputs compared
    PROBLEM   = {"M": 256, ...}            default problem; --problem overrides
    DERIVED   = {"P": "(H + 2*pad - R)//stride + 1", ...}   computed params (a --problem value wins)
    TENSORS   = {"a": "M, K", ...}         shape per pointer param (row-major, packed)
    INIT      = {"x": ("uniform", -4, 4)}  input ranges: uniform lo hi | normal sd | int lo hi | const v
    REDUCTION = "K"                        reduction length n (tolerance scaling); or {"out": expr}
    HOOKS     = {"c": {"m": "i0", "n": "i1"}}   fusion hook coordinates over the hook tensor's axes i0, i1, ...
    FLOPS     = "2*M*N*K"                  for TFLOP/s in the timing record
    def reference(t, p, k):              -> {output: float64 array}; t = inputs, p = params, k = knobs
    def torch_reference(t, p, k, torch): same with torch float64 CPU tensors

A directory on $JITKC_RUN_SPECS (<name>.run.py or <name>.py) takes precedence over the file beside the descriptor.
--tensors / --derive / --op on the command line build a kernel run spec for a kernel without an operation.
tools/check_kernel_tree.py flags a run file beside a descriptor whose operation is in the library.
"""
from .ops import SUFFIX, find_run_file, load_run_file, run_files_under  # noqa: F401
