#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Worker script for running GROUPED GEMM kernels in an isolated subprocess.

Mirrors run_one_gemm_kernel.py, but for the grouped variant:
- Receives a grouped kernel config + grouped problem via stdin as JSON
- Loads the .so library ONLY inside this subprocess
- Outputs timing results as JSON to stdout (one line per kernel, flushed)
- A GPU fault kills only this process; the parent driver can continue

A grouped problem is a LIST of (M, N, K) sub-problems run by one grouped launch.
``arch`` pins the input encoding. With ``verify`` the worst group's
max|output - reference| / max|reference| must not exceed ``verify_tol``.
``env`` on an item sets its launch options (Stream-K workgroup budget).

Input JSON format (dtype/layout default to fp16/rcr if absent):
    Single: {"so_path": "...", "problem": {"groups": [[M,N,K], ...]},
             "kernel_name": "...", "dtype": "fp16", "layout": "rcr"}
    Batch:  {"items": [{"so_path": "...", "problem": {...}, "kernel_name": "...",
             "dtype": "...", "layout": "..."}, ...]}

Output JSON format (one line per kernel):
    {"idx": 0, "ok": true, "ms": 0.123, "tflops": 456.7, "non_zero": 1,
     "group_count": 8, "kernel": "..."}
    {"idx": 1, "ok": false, "error": "...", "kernel": "..."}
"""

import functools
import json
import math
import os
import sys
from pathlib import Path

# Add dispatcher python paths from environment (os.pathsep-separated).
gemm_pypath = os.environ.get("GEMM_PYPATH", "")
if gemm_pypath:
    for p in gemm_pypath.split(os.pathsep):
        if p and p not in sys.path:
            sys.path.insert(0, p)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import host_cache  # noqa: E402
import numpy as np  # noqa: E402
from gemm_utils import (  # noqa: E402
    GroupedGemmProblem,
    GpuGroupedGemmRunner,
    _fp8_uses_ocp,
    numpy_dtype_for,
)
from run_one_gemm_kernel import (  # noqa: E402
    BLOCK,
    INPUT_SCALE,
    INPUT_SEED,
    _check,
    _check_identity,
    _launch_env,
)


def _inputs(groups, nd, verify):
    """One generator per *list*, so even equal-size groups have distinct data."""
    rng = np.random.Generator(np.random.PCG64(INPUT_SEED))

    def operand(shape):
        x = rng.standard_normal(shape, dtype=np.float32)
        x *= np.float32(INPUT_SCALE)
        return x.astype(nd)

    data = {}
    for i, (m, n, k) in enumerate(groups):
        a, b = operand((m, k)), operand((k, n))
        # .npy does not preserve ml_dtypes. Store the exact bytes, then view
        # them in the runner's input dtype when reading (also on a cache miss).
        data[f"a{i}"], data[f"b{i}"] = a.view(np.uint8), b.view(np.uint8)
        if verify:
            data[f"ref{i}"] = a.astype(np.float32) @ b.astype(np.float32)
    return data


def _check_groups(groups, outputs, data, verify, tol):
    """Never let broadcasting or a good large group mask a bad small one."""
    if not groups or outputs is None or len(outputs) != len(groups):
        raise ValueError(
            f"expected {len(groups)} group outputs, got "
            f"{None if outputs is None else len(outputs)}"
        )
    worst, index = -1.0, None
    for i, ((m, n, k), output) in enumerate(zip(groups, outputs)):
        label = f"group {i} ({m}x{n}x{k})"
        if np.shape(output) != (m, n):
            raise ValueError(
                f"{label}: output shape {np.shape(output)}, expected {(m, n)}"
            )
        got = np.asarray(output, dtype=np.float32)
        if not np.isfinite(got).all() or not got.any():
            raise ValueError(f"{label}: nonfinite or all-zero output")
        if verify:
            ref = data[f"ref{i}"]
            peak = float(np.max(np.abs(ref)))
            if not math.isfinite(peak) or peak <= 0:
                raise ValueError(f"{label}: invalid fp32 reference peak {peak}")
            check = {}
            _check(check, got, ref, peak, tol, rows=max(1, BLOCK // n))
            if not math.isfinite(check["max_rel"]):
                raise ValueError(f"{label}: nonfinite max_rel")
            if check["max_rel"] > worst:
                worst, index = check["max_rel"], i
    if not verify:
        return {}
    return {"verified": worst <= tol, "max_rel": worst, "worst_group": index}


def _run_one(
    idx,
    so_path,
    prob_dict,
    kernel_name,
    dtype="fp16",
    layout="rcr",
    verify=False,
    verify_tol=2e-2,
    arch=None,
    check_identity=False,
    cache=None,
    inputs=_inputs,
):
    """Run one library on the whole list and emit exactly one result."""
    out = {"idx": idx, "kernel": kernel_name, "ok": False}
    try:
        problem = GroupedGemmProblem.from_dict(prob_dict)
        runner = GpuGroupedGemmRunner(
            lib_path=so_path, dtype=dtype, layout=layout, arch=arch
        )
        if check_identity:
            _check_identity(runner, kernel_name)
        nd = numpy_dtype_for(dtype, use_ocp=_fp8_uses_ocp(arch) if arch else None)
        fields = {
            "op": "grouped_gemm",
            "problem": problem.to_dict(),
            "dtype": dtype,
            "arch": arch,
            "layout": layout,
            "verify": verify,
            "inputs": ["PCG64 float32", INPUT_SEED, INPUT_SCALE],
        }
        data = host_cache.cached(
            cache, fields, lambda: inputs(tuple(problem.groups), nd, verify)
        )
        # The runner takes logical A and B and handles the layout transposes.
        a = [data[f"a{i}"].view(nd) for i in range(problem.group_count)]
        b = [data[f"b{i}"].view(nd) for i in range(problem.group_count)]
        result = runner.run(a, b, problem)
        out["status"] = result.status
        if not result.success:
            out.update(
                skipped=result.unsupported,
                error=f"kernel returned status {result.status}",
            )
        elif not math.isfinite(result.time_ms) or result.time_ms <= 0:
            out.update(
                invalid_measurement=True, error=f"invalid latency_ms={result.time_ms!r}"
            )
        else:
            try:
                check = _check_groups(
                    problem.groups, result.outputs, data, verify, verify_tol
                )
            except ValueError as e:
                out.update(verified=False, error=str(e))
            else:
                out.update(
                    ok=True,
                    ms=result.time_ms,
                    tflops=result.tflops,
                    non_zero=1,
                    group_count=problem.group_count,
                    **check,
                )
    except Exception as e:
        out.update(error=f"{type(e).__name__}: {e}")
    print(json.dumps(out, allow_nan=False), flush=True)


def main():
    """Read JSON from stdin, run grouped kernel(s), output results."""
    try:
        d = json.loads(sys.stdin.buffer.read())
    except Exception as e:
        print(
            json.dumps({"idx": 0, "ok": False, "error": f"JSON parse error: {e}"}),
            flush=True,
        )
        sys.exit(1)

    # A normal sweep may batch kernels of the same problem in one process.
    inputs = functools.lru_cache(maxsize=1)(_inputs)
    for i, item in enumerate(d.get("items", [d])):
        with _launch_env(item.get("env")):
            _run_one(
                i,
                item["so_path"],
                item["problem"],
                item.get("kernel_name", "unknown"),
                item.get("dtype", "fp16"),
                item.get("layout", "rcr"),
                verify=d.get("verify", False),
                verify_tol=d.get("verify_tol", 2e-2),
                arch=item.get("arch", d.get("arch")),
                check_identity=d.get("check_identity", False),
                cache=d.get("host_cache"),
                inputs=inputs,
            )


if __name__ == "__main__":
    main()
