#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Worker script for running MX GEMM kernels in an isolated subprocess.

Speaks the run_one_gemm_kernel.py protocol (stdin JSON in, one JSON line per
kernel out) so mx_gemm_full_benchmark.py reuses the gemm_full_benchmark.py
Phase 3 runner. The payload also carries top-level ``dtype`` (fp4 | fp8) and
``arch``.

The payload's ``init`` picks the inputs. ``grid`` (default): grid-exact fp4/fp8
values with random e8m0 block scales. ``trig`` (fp4 only): example 56's default
bench data, see _trig_fp4. Either way --verify checks the per-32-K scale
handling against the numpy microscaled reference
(global max|out - ref| / max|ref|). A kernel that rejects the problem shape
(rc -2, e.g. K not a multiple of tile_k without K padding) is reported as
``skipped`` rather than as a failure.

The inputs are seeded (INPUT_SEED for A and B, SCALE_SEED for the scales), so
every kernel of a problem sees the same data in every process: an adaptive
search's trials on a problem are compared on identical inputs. The search
(mx_gemm_search.py) also sets:

- ``check_identity``: a library whose own kernel name is not the requested
  ``kernel_name`` is refused (an error naming both);
- ``search_host_data``: the worker asks to be the first process the
  out-of-memory killer ends, and an error starts with its exception's type
  (the search tells a MemoryError from a kernel's failure);
- ``host_cache`` (a ``host_cache.HostCache.spec``): the problem's packed A and
  B, scales and fp16 reference come from the search run's cache when it has
  them, else they are computed and stored there (``_host_data``): the same
  values, computed once per problem instead of once per call;
- ``prepare`` (before a problem's first call): no library is loaded; the host
  data of ``problem`` for ``dtype`` (else the dtype in ``kernel_name``) and
  ``init`` are stored in ``host_cache``, and the worker prints
  ``{"ok": true, "stored": <whether the cache holds them now>}``.
"""

import json
import os
import sys

gemm_pypath = os.environ.get("GEMM_PYPATH", "")
for p in gemm_pypath.split(os.pathsep):
    if p and p not in sys.path:
        sys.path.insert(0, p)

from mx_gemm_utils import (  # noqa: E402
    GpuMxGemmRunner,
    MxGemmProblem,
    assert_fp8_ocp_supported,
    dequantize_fp4_packed,
)
import numpy as np  # noqa: E402

INPUT_SEED, SCALE_SEED = 42, 43
# Scale bytes 124..129 are 2^-3..2^2: exercises the scales without overflowing
# the fp16 output.
SCALE_BYTES = (124, 130)
ROWS_BLOCK = 1 << 20  # about the most output elements compared at once
OOM_SCORE_ADJ = "/proc/self/oom_score_adj"
_COMMON_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "common"
)

# Midpoints between consecutive E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
_E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

# (M, N, K, dtype, init) -> [A_deq | None, B_deq | None, A, B, scale_a, scale_b,
# (ref, denom) | None]; trig inputs dequantize only for --verify.
_inputs = {}


def _trig_fp4(rng, rows, K, use_cos):
    """Packed E2M1 bytes [rows, K//2] and E8M0 scales [rows, K//32] as example 56's
    -data=trig draws them: each code is sin (A) or cos (B) of the element's linear index
    row * K + k, as float, rounded to the nearest E2M1 value (ties to even); scales are
    2^-3..2^3 (bytes 124..130). The same codes, not the same scale bits."""
    data = np.empty((rows, K // 2), dtype=np.uint8)
    k = np.arange(K, dtype=np.float64)
    f = np.cos if use_cos else np.sin
    step = max(1, (1 << 22) // K)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        x = f(np.arange(r0, r1, dtype=np.float64)[:, None] * K + k).astype(np.float32)
        a = np.abs(x)
        c = np.searchsorted(_E2M1_MIDPOINTS, a)
        c += (c % 2 == 1) & (a == _E2M1_MIDPOINTS[np.minimum(c, 6)])
        codes = c.astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 3)
        data[r0:r1] = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scales = rng.integers(124, 131, size=(rows, K // 32), dtype=np.uint8)
    return data, scales


def _make_inputs(runner, prob, init):
    """[A_deq | None, B_deq | None, A, B, scale_a, scale_b] of ``prob`` for
    ``runner``'s dtype and ``init`` (trig inputs are not dequantized)."""
    if init == "trig":
        if runner.dtype != "fp4":
            raise ValueError("init trig supports fp4 only")
        rng = np.random.default_rng(SCALE_SEED)
        a, sa = _trig_fp4(rng, prob.M, prob.K, use_cos=False)
        b, sb = _trig_fp4(rng, prob.N, prob.K, use_cos=True)
        return [None, None, a, b, sa, sb]
    a_deq, b_deq, a, b, sa, sb = runner.make_inputs(prob, seed=INPUT_SEED)
    rng = np.random.default_rng(SCALE_SEED)
    sa[:] = rng.integers(*SCALE_BYTES, size=sa.shape, dtype=np.uint8)
    sb[:] = rng.integers(*SCALE_BYTES, size=sb.shape, dtype=np.uint8)
    return [a_deq, b_deq, a, b, sa, sb]


def _inputs_for(runner, prob, init):
    key = (prob.M, prob.N, prob.K, runner.dtype, init)
    if key not in _inputs:
        _inputs[key] = [*_make_inputs(runner, prob, init), None]
    return _inputs[key]


def _reference(runner, prob, cached):
    """The fp16 reference of ``cached`` inputs (``_make_inputs``), dequantizing
    trig inputs into ``cached`` first."""
    a_deq, b_deq, a, b, sa, sb = cached[:6]
    if a_deq is None:
        a_deq = cached[0] = dequantize_fp4_packed(a, prob.K)
        b_deq = cached[1] = dequantize_fp4_packed(b, prob.K).T
    return runner.reference(a_deq, b_deq, sa, sb, prob)


def _search_host_data(runner, prob, init):
    """A search's host data of ``prob`` (``_host_data``): the inputs of
    ``_make_inputs`` as the kernel reads them, the fp16 reference and its
    max |ref|."""
    cached = _make_inputs(runner, prob, init)
    ref = _reference(runner, prob, cached)
    _, _, a, b, sa, sb = cached  # the fp32 values are not stored
    denom = float(np.max(np.abs(ref.astype(np.float32)))) or 1.0
    return {"a": a, "b": b, "sa": sa, "sb": sb, "ref": ref, "denom": np.float64(denom)}


def _host_data(runner, prob, init, spec, prepare=False):
    """``_search_host_data`` from the host cache ``spec`` (None: computed;
    ``prepare``: whether the cache holds it once stored there). The entry's
    key holds everything it depends on: the problem, the dtype, the init and
    the input seeds."""
    if _COMMON_DIR not in sys.path:
        sys.path.insert(0, _COMMON_DIR)
    import host_cache

    fields = {
        "op": "mx_gemm",
        "problem": {"M": prob.M, "N": prob.N, "K": prob.K},
        "dtype": runner.dtype,
        "init": init,
        "inputs": [INPUT_SEED, SCALE_SEED, list(SCALE_BYTES)],
    }
    return (host_cache.prepare if prepare else host_cache.cached)(
        spec, fields, lambda: _search_host_data(runner, prob, init)
    )


class _HostCodec(GpuMxGemmRunner):
    """A ``GpuMxGemmRunner`` for ``dtype`` without a library or a GPU: what
    preparing a problem needs (``make_inputs`` and ``reference``)."""

    def __init__(self, dtype, arch=None):  # the base __init__ loads the library
        if dtype == "fp8":
            assert_fp8_ocp_supported(arch)
        self.dtype = dtype
        self.arch = arch


def _dtype_of(kernel_name):
    """The dtype in an MX kernel name (mx_gemm_<dtype>_...), else None."""
    parts = (kernel_name or "").split("_")
    return parts[2] if len(parts) > 2 and parts[:2] == ["mx", "gemm"] else None


def _prepare(d):
    """Store the host data of the payload's problem in its host cache and
    print whether the cache holds it."""
    try:
        p = d["problem"]
        prob = MxGemmProblem(int(p["M"]), int(p["N"]), int(p["K"]))
        dtype = d.get("dtype") or _dtype_of(d.get("kernel_name"))
        codec = _HostCodec(dtype, d.get("arch"))
        stored = _host_data(
            codec, prob, d.get("init", "grid"), d.get("host_cache"), prepare=True
        )
        out = {"ok": True, "stored": stored}
    except Exception as e:  # the type too: str(MemoryError()) is empty
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out), flush=True)


def _first_to_go():
    """Ask to be the first process the out-of-memory killer ends (score 1000,
    which any process may set for itself); nothing where it cannot be set."""
    try:
        with open(OOM_SCORE_ADJ, "w") as f:
            f.write("1000")
    except OSError:
        pass


def _max_rel(got, ref, denom, rows=None):
    """Global max |got - ref| / denom, optionally comparing blocks of rows."""
    got = np.asarray(got)
    rows = rows or max(1, len(ref))
    maxima = [
        np.max(
            np.abs(got[i : i + rows].astype(np.float32, copy=False) - ref[i : i + rows])
        )
        for i in range(0, len(ref), rows)
    ]
    # np.max propagates a NaN in any block, just as it does on the full array.
    return float(np.max(maxima) / denom)


def _run_one(
    idx,
    item,
    dtype,
    arch,
    verify,
    verify_tol,
    init="grid",
    check_identity=False,
    host_cache=None,
    search=False,
):
    kernel_name = item.get("kernel_name", "unknown")
    out = {"idx": idx, "kernel": kernel_name}
    try:
        p = item["problem"]
        prob = MxGemmProblem(int(p["M"]), int(p["N"]), int(p["K"]))
        # CRITICAL: load the library ONLY inside this subprocess.
        runner = GpuMxGemmRunner(item["so_path"], dtype=dtype, arch=arch)
        if check_identity and runner.kernel_name != kernel_name:
            raise RuntimeError(
                f"identity mismatch: the library reports {runner.kernel_name!r}, "
                f"requested {kernel_name!r}"
            )
        if search:
            host = _host_data(runner, prob, init, host_cache)
            a, b, sa, sb = (host[k] for k in ("a", "b", "sa", "sb"))
        else:
            cached = _inputs_for(runner, prob, init)
            a, b, sa, sb = cached[2:6]
        try:
            result = runner.run(prob, a, b, sa, sb)
        except RuntimeError as e:
            if "rc=-2" not in str(e):
                raise
            out.update(ok=False, skipped=True, error=str(e))
            print(json.dumps(out), flush=True)
            return

        got = result.C
        ms = result.time_ms
        out.update(
            ok=True,
            ms=ms,
            tflops=prob.flops / (ms * 1e9) if ms > 0 else 0.0,
            non_zero=int(np.count_nonzero(got)),
        )
        if verify:
            rows = None
            if search:
                ref, denom = host["ref"], float(host["denom"])
                rows = max(1, ROWS_BLOCK // max(1, ref.shape[1]))
            else:
                if cached[6] is None:
                    r = _reference(runner, prob, cached).astype(np.float32)
                    cached[6] = (r, float(np.max(np.abs(r))) or 1.0)
                ref, denom = cached[6]
            max_rel = _max_rel(got, ref, denom, rows)
            out.update(max_rel=max_rel, verified=bool(max_rel <= verify_tol))
    except Exception as e:
        error = str(e)
        if search:  # str(MemoryError()) is ""
            error = f"{type(e).__name__}: {error}"
        out.update(ok=False, error=error)
    print(json.dumps(out), flush=True)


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

    if d.get("prepare") or d.get("search_host_data"):
        _first_to_go()
    if d.get("prepare"):
        _prepare(d)
        return

    host_cache = d.get("host_cache")
    search = bool(d.get("search_host_data")) or host_cache is not None
    for i, item in enumerate(d.get("items", [d])):
        _run_one(
            i,
            item,
            d["dtype"],
            d.get("arch"),
            bool(d.get("verify", False)),
            float(d.get("verify_tol", 2e-2)),
            d.get("init", "grid"),
            check_identity=bool(d.get("check_identity", False)),
            host_cache=host_cache,
            search=search,
        )


if __name__ == "__main__":
    main()
