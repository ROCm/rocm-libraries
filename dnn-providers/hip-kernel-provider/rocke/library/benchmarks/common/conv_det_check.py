# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Bitwise determinism and accuracy check of one cached conv kernel launch.

Picks one kernel out of an AOT cache by its label (as the benchmark tables
print it, ``<label> [@split_k=<d>[/full<t>]]``), binds it exactly as
``benchmark_implicit_gemm_conv.py --run-from-cache`` does, and

* **determinism** (default): launches it ``--runs`` times (>= 20) on the same
  inputs and compares every output bitwise with the first. By default the
  launches are steady state, as a caller runs a bound kernel call after call:
  ``--batch`` bindings (each its own output and launch scratch, the scratch
  zeroed once at binding) are each relaunched until ``--runs`` launches are
  done, so counters and slots the kernel must reset itself are reused; the
  output is re-initialised before every launch (``--output-init``: zeroed, as
  the benchmark's verify does, or poisoned with 0xFF bytes to check the call
  writes or clears every element itself: an element of the first output whose
  bytes are all still 0xFF (``unwritten_elements``), or any non-finite element
  (``nonfinite_elements``: a launch that accumulated into the poison), fails
  the check). ``--fresh`` binds every launch anew
  instead (a freshly allocated, zeroed output and launch scratch each). The
  ``--batch`` launches of a round are queued back to back before they are read
  back. Reports identical yes/no, the number of differing launches and the
  max ulp difference. ``--save FILE`` writes the first output (and its
  sha256) so a run on another GPU can be compared with ``--against FILE``.
* **accuracy** (``--acc``): max / mean / L2 relative error of the output vs an
  float64 (``--ref fp64``, default) or float32 (the same reference rounded to
  float32) numpy reference computed from the same inputs, plus the same numbers for the reference rounded to the
  output dtype (the floor no kernel can beat). Scale-free: every error is
  divided by the reference's own max / mean / norm.

Data: ``--data train`` (default) is training-like -- x ~ N(0,1), W Kaiming
normal (std sqrt(2 / (C*Z*Y*X))), dY ~ N(0,1); ``--data uniform`` is the
benchmark's U(-1, 1).

Prints one ``RESULT {json}`` line. Exit status 0 when every check run passed
(deterministic -- not checked with ``--no-det`` --, with ``--output-init
poison`` no unwritten or non-finite element, and, with ``--against``, identical to FILE),
1 when a check fails, 2 on usage errors.

Example::

  python benchmarks/common/conv_det_check.py --cache CACHE --arch gfx942 \\
      --miopen-cmd "MIOpenDriver convbfp16 ... -F 4 ..." \\
      --kernel "wgrad-implicit_gemm-...-llvm22 @split_k=304" --runs 20 --acc
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np

_DIR_OF_F = {1: "fwd", 2: "dgrad", 4: "wgrad"}


def _parse_launch(label: str):
    from benchmarks.common.benchmark_implicit_gemm_conv import TailSplit

    want = " ".join(label.split())
    m = re.search(r"@split_k=(\d+)(?:/full(\d+))?", want)
    sk = None
    if m:
        sk = int(m.group(1))
        if m.group(2) is not None:
            sk = TailSplit(sk, int(m.group(2)))
    return want.split()[0], sk


def _shapes(problem, direction):
    nhwc = (problem.N, problem.Di, problem.Hi, problem.Wi, problem.C)
    nhwk = (problem.N, problem.Do, problem.Ho, problem.Wo, problem.K)
    krsc = (problem.K, problem.Z, problem.Y, problem.X, problem.cpg)
    if direction == "wgrad":
        return nhwk, nhwc, krsc
    if direction == "dgrad":
        return nhwk, krsc, nhwc
    return nhwc, krsc, nhwk


#: Host storage of each element type: bf16 is raw ``uint16`` bits.
_HOST_DTYPE = {"fp16": np.float16, "bf16": np.uint16, "fp32": np.float32}


def _decode(a, dtype: str):
    """The values of a host array of element type ``dtype``, as float32."""
    from rocke.numeric.bf16 import bf16_to_f32

    return bf16_to_f32(a) if dtype == "bf16" else a.astype(np.float32)


def _encode(v, dtype: str):
    """``v`` rounded (to nearest even) to the host storage of ``dtype``."""
    from rocke.numeric.bf16 import f32_to_bf16

    if dtype == "bf16":
        return f32_to_bf16(np.asarray(v, dtype=np.float32))
    return np.asarray(v).astype(_HOST_DTYPE[dtype])


def make_inputs(problem, direction, data: str, seed: int, dtype: str):
    """(A, B) host arrays (storage of ``dtype``) bound to the A / B kernarg slots."""
    a_shape, b_shape, _ = _shapes(problem, direction)
    g = np.random.default_rng(seed)
    fan_in = problem.cpg * problem.Z * problem.Y * problem.X
    w_std = (2.0 / fan_in) ** 0.5

    def act(shape):
        if data == "uniform":
            return _encode(g.uniform(-1, 1, shape).astype(np.float32), dtype)
        return _encode(g.standard_normal(shape, dtype=np.float32), dtype)

    def wt(shape):
        if data == "uniform":
            return _encode(g.uniform(-1, 1, shape).astype(np.float32), dtype)
        return _encode(
            g.standard_normal(shape, dtype=np.float32) * np.float32(w_std), dtype
        )

    if direction == "wgrad":  # dY, X
        return act(a_shape), act(b_shape)
    if direction == "dgrad":  # dY, W
        return act(a_shape), wt(b_shape)
    return act(a_shape), wt(b_shape)  # X, W


def reference(problem, direction, A, B, ref: str, dtype: str):
    """float64 reference in the kernel's output layout from the host inputs
    ``A``, ``B`` (storage of ``dtype``); ``ref="fp32"`` rounds it to float32."""
    from builders.common.conv_reference import (
        conv_dgrad_reference,
        conv_fwd_reference,
        conv_wgrad_reference,
    )

    a, b = _decode(A, dtype).astype(np.float64), _decode(B, dtype).astype(np.float64)
    if direction == "wgrad":  # A = dY, B = X
        out = conv_wgrad_reference(b, a, problem)
    elif direction == "dgrad":  # A = dY, B = W
        out = conv_dgrad_reference(a, b, problem)
    else:  # A = X, B = W
        out = conv_fwd_reference(a, b, problem)
    return out.astype(np.float32) if ref == "fp32" else out


def accuracy(out_h, ref_h, dtype: str):
    """Relative errors of the output ``out_h`` (storage of ``dtype``) against the
    reference ``ref_h``, the same for the reference rounded to ``dtype`` (the
    floor), and the distance in output ulps from the correctly rounded reference."""
    ref_t = ref_h.astype(np.float64)

    def stats(o):
        d = np.abs(o - ref_t)
        r = np.abs(ref_t)
        return {
            "max_rel": float(d.max() / r.max()),
            "mean_rel": float(d.mean() / r.mean()),
            "l2_rel": float(
                np.linalg.norm((o - ref_t).ravel()) / np.linalg.norm(ref_t.ravel())
            ),
        }

    rr = _encode(ref_h, dtype)
    s = stats(_decode(out_h, dtype).astype(np.float64))
    fl = stats(_decode(rr, dtype).astype(np.float64))
    s.update({f"floor_{k}": v for k, v in fl.items()})
    # finer: distance in output ulps from the correctly rounded reference
    s["frac_ne_rounded_ref"] = float((_ordered(out_h) != _ordered(rr)).mean())
    s["max_ulp_vs_rounded_ref"] = max_ulp(out_h, rr)
    return s


def _ordered(t):
    """Sign-magnitude float bits -> monotonic integers (ulp distance = difference)."""
    if t.dtype.itemsize == 2:
        i = t.view(np.int16).astype(np.int32)
        return np.where(i < 0, -(i & 0x7FFF), i)
    i = t.view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def count_unwritten(t) -> int:
    """Elements of the host array ``t`` whose bytes are all 0xFF: the
    ``--output-init poison`` pattern, left in place by a launch that neither wrote
    nor cleared them (no conv output holds the all-ones NaN from finite inputs)."""
    u8 = (
        np.ascontiguousarray(t).reshape(-1).view(np.uint8).reshape(-1, t.dtype.itemsize)
    )
    return int((u8 == 0xFF).all(axis=1).sum())


def max_ulp(a, b) -> int:
    return int(np.abs(_ordered(a) - _ordered(b)).max())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache", required=True, help="AOT kernel cache directory")
    ap.add_argument("--arch", default="gfx942")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--miopen-cmd")
    src.add_argument(
        "--miopen-file", help="case file; --line picks the line (1-based, default 1)"
    )
    ap.add_argument("--line", type=int, default=1)
    ap.add_argument(
        "--kernel", required=True, help="kernel label [@split_k=<d>[/full<t>]]"
    )
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument(
        "--batch", type=int, default=4, help="launches queued back to back per readback"
    )
    ap.add_argument("--no-det", action="store_true", help="skip the determinism runs")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="bind every launch anew (fresh zeroed output and launch scratch) instead of "
        "relaunching --batch bindings (steady state, the default)",
    )
    ap.add_argument(
        "--output-init",
        choices=["zero", "poison"],
        default="zero",
        help="steady state: the output before every launch -- zeroed, or 0xFF bytes "
        "(NaN in 16-bit dtypes) for a call that must write or clear all of it; "
        "an element still all-0xFF, or non-finite, after the launch fails the "
        "check",
    )
    ap.add_argument(
        "--acc", action="store_true", help="accuracy vs the fp64/fp32 reference"
    )
    ap.add_argument("--ref", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--data", default="train", choices=["train", "uniform"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--save", help="write the first output + its sha256 here (numpy .npz)"
    )
    ap.add_argument(
        "--against", help="compare the first output with a --save file (another GPU)"
    )
    args = ap.parse_args(argv)
    if args.fresh and args.output_init == "poison":
        # A fresh binding zeroes its output: the poison check would not run.
        ap.error("--output-init poison is a steady-state check; drop --fresh")

    from benchmarks.common import benchmark_implicit_gemm_conv as big
    from benchmarks.common.det_classify import classify
    from benchmarks.common.kernel_cache import KernelCache
    from benchmarks.common.module_cache import ModuleCache
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    if args.miopen_file:
        lines = [
            l
            for l in Path(args.miopen_file).read_text().splitlines()
            if l.strip().startswith("MIOpenDriver") or "MIOpenDriver" in l
        ]
        cmd = lines[args.line - 1]
    else:
        cmd = args.miopen_cmd
    problem, dtype, forw = big.parse_miopen_cmd(cmd)
    direction = _DIR_OF_F.get(int(forw))
    if direction is None:
        print(f"error: -F {forw}: one direction per check (1/2/4)", file=sys.stderr)
        return 2
    label, split_k = _parse_launch(args.kernel)

    cache = KernelCache(Path(args.cache), args.arch)
    run_problem = big._launch_problem(direction, problem)
    batch_chunks = big._batch_chunks(direction, run_problem, dtype)
    fit_problem = dc_replace(run_problem, N=batch_chunks[0][1])
    hits = [
        c
        for c in cache.compatible(fit_problem, direction=direction)
        if c[0].label() == label
    ]
    if not hits:
        print(
            f"error: {label} not in {args.cache} (or cannot run this case)",
            file=sys.stderr,
        )
        return 2
    ident, hsaco_path, meta = hits[0]
    det_cls, det_why = classify(direction, ident, split_k)

    A_t, B_t = make_inputs(problem, direction, args.data, args.seed, dtype)
    _, _, d_shape = _shapes(problem, direction)
    D_t = np.empty(d_shape, dtype=_HOST_DTYPE[dtype])

    def u8(t):
        return (ctypes.c_uint8 * t.nbytes).from_address(t.ctypes.data)

    rt = Runtime()
    A_dev, B_dev = rt.alloc(A_t.nbytes), rt.alloc(B_t.nbytes)
    rt.memcpy_h2d(A_dev, u8(A_t), A_t.nbytes)
    rt.memcpy_h2d(B_dev, u8(B_t), B_t.nbytes)
    modules = ModuleCache(0)
    launcher = modules.launcher(
        hsaco_path=hsaco_path,
        kernel_name=meta["kernel_name"],
        signature=big._signature_for_identity(ident, dtype),
    )
    stage2: dict = {}
    sizes = (A_t.nbytes, B_t.nbytes, D_t.nbytes)

    def bind(d_dev, live):
        bound = big._cached_bind_batch(
            batch_chunks,
            direction,
            run_problem,
            ident,
            meta,
            rt,
            launcher,
            dtype,
            split_k,
            (A_dev, B_dev, d_dev),
            sizes,
            args.arch,
            stage2,
            KernelLauncher,
            LaunchConfig,
            live,
        )
        if bound is None:
            raise SystemExit(2)
        return bound

    result = {
        "kernel": args.kernel.strip(),
        "case": problem.short(),
        "direction": direction,
        "classified_deterministic": det_cls,
        "classify_reason": det_why,
        "gpu": __import__("os").environ.get("HIP_VISIBLE_DEVICES", ""),
        "data": args.data,
    }

    outs_first = None
    n_diff, worst_ulp, n_done, worst_rel = 0, 0, 0, 0.0
    t0 = time.time()
    runs = 1 if args.no_det else max(1, args.runs)
    init = 0xFF if (args.output_init == "poison" and not args.fresh) else 0

    def _compare(d):
        nonlocal outs_first, n_diff, worst_ulp, worst_rel
        o = np.empty_like(D_t)
        rt.memcpy_d2h(u8(o), d, D_t.nbytes)
        if outs_first is None:
            outs_first = o
        elif not np.array_equal(o.view(np.uint8), outs_first.view(np.uint8)):
            n_diff += 1
            worst_ulp = max(worst_ulp, max_ulp(o, outs_first))
            f0 = _decode(outs_first, dtype)
            worst_rel = max(
                worst_rel,
                float(
                    np.abs(_decode(o, dtype) - f0).max() / max(np.abs(f0).max(), 1e-30)
                ),
            )

    steady = []  # (output, run) of the reused bindings
    steady_live: list = []
    if not args.fresh:
        for _ in range(min(max(1, args.batch), runs)):
            d = rt.alloc(D_t.nbytes)
            run, _lbl = bind(d, steady_live)
            steady.append((d, run))
    while n_done < runs:
        nb = min(max(1, args.batch), runs - n_done)
        if args.fresh:
            bufs, live, runs_fn = [], [], []
            for _ in range(nb):
                d = rt.alloc(D_t.nbytes)
                rt.memset(d, 0, D_t.nbytes)
                run, _lbl = bind(d, live)
                bufs.append(d)
                runs_fn.append(run)
        else:
            bufs = [d for d, _ in steady[:nb]]
            runs_fn = [run for _, run in steady[:nb]]
            for d in bufs:
                rt.memset(d, init, D_t.nbytes)
        for run in runs_fn:  # queued back to back, one drain
            run()
        synchronize_and_release()
        for d in bufs:
            _compare(d)
            if args.fresh:
                rt.free(d)
            n_done += 1
        if args.fresh:
            big._free_extras(rt, live)
    for d, _ in steady:
        rt.free(d)
    big._free_extras(rt, steady_live)
    sha = hashlib.sha256(outs_first.tobytes()).hexdigest()
    result.update(
        {
            "runs": n_done,
            "launch_mode": "fresh" if args.fresh else f"steady/{args.output_init}",
            "identical": n_diff == 0,
            "n_differing_runs": n_diff,
            "max_ulp": worst_ulp,
            "max_rel_diff": worst_rel,
            "sha256": sha,
            "det_seconds": round(time.time() - t0, 2),
        }
    )
    if init == 0xFF:
        result["unwritten_elements"] = count_unwritten(outs_first)
        result["nonfinite_elements"] = int(
            (~np.isfinite(_decode(outs_first, dtype))).sum()
        )
    if args.save:
        with open(args.save, "wb") as f:
            np.savez(
                f,
                out=outs_first,
                sha256=sha,
                kernel=args.kernel,
                case=problem.short(),
            )
    if args.against:
        with open(args.against, "rb") as f:
            other = np.load(f, allow_pickle=False)["out"]
        same = np.array_equal(other.view(np.uint8), outs_first.view(np.uint8))
        result.update(
            {
                "against": args.against,
                "against_identical": same,
                "against_max_ulp": 0 if same else max_ulp(other, outs_first),
            }
        )
    if args.acc:
        ref_t = reference(problem, direction, A_t, B_t, args.ref, dtype)
        result["acc"] = accuracy(outs_first, ref_t, dtype)
        result["acc"]["ref"] = args.ref
        del ref_t
    rt.free(A_dev)
    rt.free(B_dev)
    print("RESULT " + json.dumps(result), flush=True)
    ok = (
        (args.no_det or result["identical"])
        and result.get("against_identical", True)
        and result.get("unwritten_elements", 0) == 0
        and result.get("nonfinite_elements", 0) == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
