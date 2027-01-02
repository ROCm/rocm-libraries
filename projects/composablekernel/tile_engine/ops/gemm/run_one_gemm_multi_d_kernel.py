#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Worker script for running Multi-D GEMM kernels in an isolated subprocess.

Multi-D is a single-problem GEMM that fuses ``num_d`` extra D operands into the
epilogue: ``E = elementwise_op(A @ B, D0, D1, ...)``. It has its own C ABI
(``dispatcher_run_multi_d_gemm``) and runner (``GpuMultiDGemmRunner``); the
Multi-D specifics live entirely in the force-included kernel and
``multi_d_gemm_ctypes_lib.cpp``.

- Receives kernel config + problem via stdin as JSON
- Loads the .so library ONLY inside this subprocess
- Outputs timing results as JSON to stdout (one line per kernel, flushed)
- A GPU fault kills only this process; the parent driver can continue

Input JSON format (only these fields are consumed):
    Single: {"so_path": "...", "problem": {"M":.., "N":.., "K":..},
             "kernel_name": "..."}
    Batch:  {"items": [ {single-item fields}, ... ]}

The problem may carry ``d_strides`` ([[row stride, batch stride], ...], see
gemm_utils.problem_d_strides): D_i then has that row stride (0 = a bias added to
every row), through the strided ABI. Without it every D is a packed M x N tensor,
through the original ABI.

The D-tensor count is read off the .so (``dispatcher_get_num_d_tensors``) and the
element-wise op is parsed from ``kernel_name`` (``..._multid_<op>_d<num_d>``), so
no ``num_d`` / ``elementwise_op`` need be supplied -- any such keys are ignored.

Optional top-level keys ``verify`` (bool) and ``verify_tol`` (float) enable an
fp32 numpy reference check; when set, each OK result also carries ``verified``
and ``max_rel``.

Output JSON format (one line per kernel):
    {"idx": 0, "ok": true, "ms": 0.123, "tflops": 456.7, "non_zero": 1, "kernel": "..."}
    {"idx": 0, "ok": true, ..., "verified": true, "max_rel": 1.1e-3}   # with --verify
    {"idx": 1, "ok": false, "error": "...", "kernel": "..."}
"""

import json
import os
import sys

# Add dispatcher python paths from environment (os.pathsep-separated).
gemm_pypath = os.environ.get("GEMM_PYPATH", "")
if gemm_pypath:
    for p in gemm_pypath.split(os.pathsep):
        if p and p not in sys.path:
            sys.path.insert(0, p)

from gemm_utils import (  # noqa: E402
    MultiDGemmProblem,
    GpuMultiDGemmRunner,
    _sweep_inputs,
    d_tensor_inputs,
    d_tensor_max_rel,
)
import numpy as np  # noqa: E402


def _run_one(idx, so_path, prob_dict, kernel_name, verify=False, verify_tol=2e-2):
    """Run a single multi_d kernel and emit its result as one JSON line."""
    try:
        M = int(prob_dict["M"])
        N = int(prob_dict["N"])
        K = int(prob_dict["K"])

        # CRITICAL: load the library ONLY inside this subprocess. The runner reads
        # dtype + layout off the kernel name and the D-tensor count off the .so.
        runner = GpuMultiDGemmRunner(lib_path=so_path)
        num_d = runner.num_d_tensors  # authoritative: baked into the kernel
        # No d_strides: packed M x N Ds through the original ABI, so a library
        # without the strided entry point still runs.
        given = prob_dict.get("d_strides")
        d_strides = given or [(N, 0)] * num_d
        problem = MultiDGemmProblem(
            M=M,
            N=N,
            K=K,
            num_d=num_d,
            stride_ds=[rs for rs, _ in given] if given else None,
        )

        # Shared sweep inputs, so the verify reference GEMM is reused across the
        # kernels of a shape (gemm_utils._sweep_cached).
        A, B = _sweep_inputs((M, K), (K, N))
        Ds = d_tensor_inputs(M, N, d_strides)
        if not given:
            # Packed defaults are logical (M, N) matrices so column-major D
            # kernels (e.g. rccc) transpose them in GpuMultiDGemmRunner.run.
            Ds = [d.reshape(M, N) for d in Ds]

        result = runner.run(A, B, Ds, problem)

        if result.success:
            non_zero = (
                int(np.count_nonzero(result.output))
                if result.output is not None
                else 0
            )
            out = {
                "idx": idx,
                "ok": True,
                "ms": result.time_ms,
                "tflops": result.tflops,
                "non_zero": non_zero,
                "kernel": kernel_name,
            }
            if verify:
                # A/B/D quantized exactly as the device sees them, so the metric
                # isolates compute error from input quantization.
                max_rel = d_tensor_max_rel(runner, A, B, Ds, d_strides, result.output)
                out["max_rel"] = max_rel
                out["verified"] = bool(max_rel <= verify_tol)
            print(json.dumps(out), flush=True)
        else:
            print(
                json.dumps(
                    {
                        "idx": idx,
                        "ok": False,
                        "error": f"kernel returned status {result.status}",
                        "kernel": kernel_name,
                    }
                ),
                flush=True,
            )

    except Exception as e:
        print(
            json.dumps(
                {"idx": idx, "ok": False, "error": str(e), "kernel": kernel_name}
            ),
            flush=True,
        )


def main():
    """Read JSON from stdin, run kernel(s), output results."""
    try:
        d = json.loads(sys.stdin.buffer.read())
    except Exception as e:
        print(
            json.dumps({"idx": 0, "ok": False, "error": f"JSON parse error: {e}"}),
            flush=True,
        )
        sys.exit(1)

    verify = bool(d.get("verify", False))
    verify_tol = float(d.get("verify_tol", 2e-2))

    if "items" in d:
        for i, item in enumerate(d["items"]):
            _run_one(
                i,
                item["so_path"],
                item["problem"],
                item.get("kernel_name", "unknown"),
                verify=verify,
                verify_tol=verify_tol,
            )
    else:
        _run_one(
            0,
            d["so_path"],
            d["problem"],
            d.get("kernel_name", "unknown"),
            verify=verify,
            verify_tol=verify_tol,
        )


if __name__ == "__main__":
    main()
