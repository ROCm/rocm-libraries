#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests of `jitkc-tools run` and its oracle layer.

  test_jitkc_run.py BUILD                 nogpu: oracle/ErrorBudget/policy, fusion interpreter, dtypes, expressions,
                                        the operation library, and every pre-GPU rejection of the CLI (with the
                                        GPU lock held elsewhere: a rejected request must not wait for it)
  test_jitkc_run.py BUILD --gpu TARGET    gpu: runs of jitkc's test kernels against their CPU references, fused runs
                                        (the fusion vocabulary on stencil2d: FUSION_CASES; dry runs of each in the nogpu
                                        part), a differential (variant) run and a timed run

Every kernel used here is a test kernel (tests/kernels; their descriptors name operations of the library in ops/). A
kernel tree runs its own kernels with tools/run_cases.py.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
import numpy as np  # noqa: E402

from jitkc_run import (
    dtypes,
    expr,
    fusion,
    lock,
    ops,
    oracle,
    refs,
    runner,
)  # noqa: E402

JITKC_TOOLS = os.path.join(B, "tools", "jitkc-tools")
GPU_LOCK = os.path.join(B, "tools", "gpu_lock.py")
FAILS = []


def check(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def jitkc_tools_run(build, *args, lock_path=None, timeout=300, env=None):
    cmd = [sys.executable, JITKC_TOOLS, "run", "--build", build] + list(args)
    if lock_path:
        cmd += ["--lock-path", lock_path]
    t0 = time.monotonic()
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=dict(os.environ, **(env or {})),
    )
    try:
        rec = json.loads(r.stdout)
    except json.JSONDecodeError:
        rec = {"_stdout": r.stdout[-800:], "_stderr": r.stderr[-800:]}
    return r.returncode, rec, time.monotonic() - t0


KERNELS = os.path.join(B, "tests", "kernels")


def kdesc(name):
    return os.path.join(KERNELS, name, name + ".jitkcd.json")


# ------------------------------------------------------------------------------------------- unit
def unit():
    # ErrorBudget: exact remainder, strictly below; B + M >= T rejected
    eb = oracle.ErrorBudget(0.02, 0.002, 0.001)
    check(
        eb.limit < 0.017 and eb.limit > 0.0169999,
        "ErrorBudget limit strictly below T - B - M",
    )
    check(
        eb.ok(0.0169) and not eb.ok(0.017) and not eb.ok(float("nan")),
        "ErrorBudget accepts below, rejects at limit and NaN",
    )
    try:
        oracle.ErrorBudget(0.01, 0.01)
        check(False, "ErrorBudget rejects B >= T")
    except ValueError:
        check(True, "ErrorBudget rejects B >= T")
    # policy lookups
    t, row = oracle.tolerance("dot", "f16")
    check(t == 4e-3 and row["n_ref"] == 4608, "policy dot/f16 = 4e-3")
    t2, _ = oracle.tolerance("dot", "f16", n=4608 * 4)
    check(abs(t2 - 8e-3) < 1e-12, "policy scales by sqrt(n / n_ref) above n_ref")
    try:
        oracle.tolerance("dot", "f8")
        check(False, "policy: a missing row is an error")
    except oracle.PolicyError:
        check(True, "policy: a missing row is an error")
    # a kernel's own rows and budgets (<kernel>.test.json beside the descriptor) win over the defaults
    with tempfile.TemporaryDirectory() as td:
        desc, plain = os.path.join(td, "k.jitkcd.json"), os.path.join(
            td, "plain.jitkcd.json"
        )
        open(desc, "w", newline="\n").write(
            "{}"
        )  # the test file must sit beside a descriptor
        json.dump(
            {
                "schema": "jitkc.kernel-test/v0",
                "tolerances": [
                    {
                        "class": "dot",
                        "dtype": "f16",
                        "acc": "f32",
                        "tol": 1e-3,
                        "n_ref": 64,
                        "why": "test",
                    }
                ],
                "budgets": [
                    {
                        "target": "gfx11*",
                        "limits": {"vgpr_spill": {"max": 3}},
                        "why": "test",
                    }
                ],
            },
            open(os.path.join(td, "k.test.json"), "w", newline="\n"),
        )
        t, row = oracle.tolerance("dot", "f16", descriptor=desc)
        check(
            t == 1e-3 and row["source"].endswith("k.test.json"),
            "policy: the kernel's own row wins",
        )
        t, _ = oracle.tolerance("dot", "f16", n=256, descriptor=desc)
        check(abs(t - 2e-3) < 1e-15, "policy: the kernel's row scales by its own n_ref")
        t, _ = oracle.tolerance("dot", "bf16", descriptor=desc)
        check(t == 2e-2, "policy: classes the kernel does not override use the default")
        t, _ = oracle.tolerance("dot", "f16", descriptor=plain)
        check(t == 4e-3, "policy: a kernel without a test file uses the defaults")
        b = oracle.kernel_policy.budget_for(desc, "gfx1151")
        check(
            b["vgpr_spill"]["max"] == 3 and b["scratch_bytes"]["max"] == 0,
            "budgets: the kernel's entry overrides its target only",
        )
        b = oracle.kernel_policy.budget_for(desc, "gfx942")
        check(b["vgpr_spill"]["max"] == 0, "budgets: other targets keep the default")
        check(
            b["sgpr_spill_lanes"]["max"] == 0 and b["sgpr_spill_memory"]["max"] == 0,
            "budgets: the default forbids SGPR spills to VGPR lanes and to memory, separately",
        )
        # A kernel may allow lane spills and still forbid memory spills; its total (pre-split) sgpr_spill
        # limit bounds its lane spills too.
        for limits, lanes, memory in (
            ({"sgpr_spill_lanes": {"max": 12}}, 12, 0),
            ({"sgpr_spill": {"max": 7}}, 7, 0),
            ({"sgpr_spill": {"max": 7}, "sgpr_spill_lanes": {"max": 2}}, 2, 0),
            ({"sgpr_spill_memory": {"max": 4}}, 0, 4),
        ):
            json.dump(
                {
                    "schema": "jitkc.kernel-test/v0",
                    "budgets": [{"target": "*", "limits": limits, "why": "test"}],
                },
                open(os.path.join(td, "k.test.json"), "w", newline="\n"),
            )
            oracle.kernel_policy._cache.clear()
            b = oracle.kernel_policy.budget_for(desc, "gfx942")
            check(
                b["sgpr_spill_lanes"]["max"] == lanes
                and b["sgpr_spill_memory"]["max"] == memory,
                "budgets: %s -> lanes <= %d, memory <= %d"
                % (sorted(limits), lanes, memory),
            )
        check(
            oracle.kernel_policy.check_test_file(os.path.join(td, "k.test.json")) == [],
            "a valid kernel test file passes",
        )
        json.dump(
            {
                "schema": "jitkc.kernel-test/v0",
                "budgets": [{"target": "*", "limits": {"vgprs": {"max": 1}}}],
            },
            open(os.path.join(td, "k.test.json"), "w", newline="\n"),
        )
        errs = oracle.kernel_policy.check_test_file(os.path.join(td, "k.test.json"))
        check(
            any("why" in e for e in errs) and any("vgprs" in e for e in errs),
            "a budget without why or with an unknown resource fails",
        )
    # the C++ copy matches the JSON
    inc = open(os.path.join(B, "tests", "common", "tolerances.inc")).read()
    check(
        all(
            '{.cls="%s", .dtype="%s", .acc="%s", .tol=%r,'
            % (r["class"], r["dtype"], r["acc"], r["tol"])
            in inc
            for r in oracle.policy()["rows"]
        ),
        "tolerances.inc carries every policy row",
    )
    # relmax1
    m = oracle.relmax1(np.array([1.0, 10.0, 0.5]), np.array([1.0, 10.5, 0.5]))
    check(
        abs(m["max_err"] - 0.5 / 10.5) < 1e-15 and m["worst_index"] == [1],
        "relmax1 = |d| / max(1, |ref|), worst index",
    )
    m = oracle.relmax1(np.array([np.nan, 0.0]), np.array([1.0, 0.0]))
    check(
        m["nonfinite"] == 1 and m["max_err"] == float("inf"),
        "relmax1 flags NaN (unwritten 0xff output)",
    )
    m = oracle.relmax1(np.array([-np.inf]), np.array([-np.inf]))
    check(m["max_err"] == 0.0, "relmax1: matching -inf (fully masked LSE) is exact")
    # dtypes
    v = np.array([1.0, 1.00390625, 1.01171875, -2.5, 3.0e38])
    check(
        np.array_equal(dtypes.round_to(v, "bf16")[:4], [1.0, 1.0, 1.015625, -2.5]),
        "bf16 encode rounds to nearest even",
    )
    check(
        np.array_equal(
            dtypes.round_to(np.array([0.1]), "f16"),
            np.float16(0.1).astype(np.float64)[None],
        ),
        "f16 round trip",
    )
    # expressions
    check(expr.shape("M, K // 2", {"M": 4, "K": 8}) == (4, 4), "expr shape")
    check(expr.evaluate("ceil_div(n, 256)", {"n": 257}) == 2, "expr ceil_div")
    for bad in ("__import__('os')", "x.__class__", "open('f')"):
        try:
            expr.evaluate(bad, {"x": 1})
            check(False, "expr rejects %r" % bad)
        except expr.ExprError:
            check(True, "expr rejects %r" % bad)
    # fusion interpreter
    coords = {
        "m": np.arange(2)[:, None] + np.zeros((1, 3), int),
        "n": np.zeros((2, 1), int) + np.arange(3)[None, :],
    }
    acc = np.array([[-1.0, 0.5, 7.0], [2.0, -3.0, 1.0]])
    scale = np.array([1.0, 2.0, 3.0])
    out = fusion.apply_chain(
        [
            {"op": "mul", "rhs": {"param": "s", "index": ["n"]}},
            {"op": "relu", "lo": 0.0, "hi": 6.0, "slope": 0.1},
        ],
        acc,
        coords,
        {},
        {"s": scale},
    )
    want = np.array([[-0.1, 1.0, 6.0], [2.0, -0.6, 3.0]])
    check(np.allclose(out, want), "fusion: per-channel mul then relu{lo,hi,slope}")
    out = fusion.apply_chain(
        [{"op": "sub", "rhs": 1.0, "reverse": True}], acc, coords, {}, {}
    )
    check(np.allclose(out, 1.0 - acc), "fusion: reverse sub")
    res = np.arange(6.0)
    out = fusion.apply_chain(
        [
            {
                "op": "add",
                "rhs": {"param": "r", "index": ["m", "n"], "strides": ["N", 1]},
            }
        ],
        acc,
        coords,
        {"N": 3},
        {"r": res},
    )
    check(np.allclose(out, acc + res.reshape(2, 3)), "fusion: strided residual add")
    sizes = fusion.operand_sizes(
        {
            "hooks": {
                "c": [
                    {
                        "op": "add",
                        "rhs": {"param": "r", "index": ["m", "n"], "strides": ["N", 1]},
                    }
                ]
            }
        },
        {"c": coords},
        {"N": 3},
    )
    check(sizes == {"r": 6}, "fusion: operand size from the largest offset")
    # the operation library: every operation loads, names its references, and its smoke problem is complete
    lib = ops.library()
    check(
        {
            "add",
            "copy",
            "softmax",
            "rmsnorm",
            "layernorm",
            "gemm",
            "conv2d_fwd",
            "conv3d_fwd",
            "conv_fprop",
            "conv_dgrad",
            "conv_wgrad",
        }
        <= set(lib),
        "operation library lists its operations (%s)" % ", ".join(sorted(lib)),
    )
    for name in sorted(lib):
        try:
            op = ops.load_library_op(name)
            complete = [set(op.complete(sm)) >= set(op.scalars) for sm in op.smokes]
            ok = (
                op.has_cpu
                and op.has_torch
                and all(complete)
                and all(t.get("class") for t in op.tensors.values() if t["io"] != "in")
            )
            check(
                ok,
                "operation %s: references, complete smoke problems (%d), output classes"
                % (name, len(complete)),
            )
        except (ops.OpError, expr.ExprError) as e:
            check(False, "operation %s loads: %s" % (name, e))
    for what, bad in (
        ("unknown key", {"name": "x", "scalars": {}, "tensorz": {}}),
        (
            "tensor dims over an unknown role",
            {"name": "x", "scalars": {"n": "int"}, "tensors": {"a": {"dims": ["m"]}}},
        ),
        (
            "layout not a permutation",
            {
                "name": "x",
                "scalars": {"n": "int"},
                "tensors": {"a": {"dims": ["n"], "layout": [1]}},
            },
        ),
        ("missing reference function", {"name": "x", "reference": "refs.nosuch"}),
        (
            "smoke sets an unknown role",
            {"name": "x", "scalars": {"n": "int"}, "smoke": {"m": 1}},
        ),
    ):
        try:
            ops.from_dict(bad, "test")
            check(False, "operation rejects: " + what)
        except ops.OpError:
            check(True, "operation rejects: " + what)
    # logical axes over memory: packed strides in a layout, and the span of a strided tensor
    check(
        runner._packed([2, 3, 4, 5], [0, 2, 3, 1]) == [60, 1, 15, 3],
        "packed strides of NHWC as [N, C, H, W]",
    )
    check(
        runner._storage({"dims": [4, 3], "strides": [1, 4]}) == 12,
        "storage of a transposed tensor",
    )
    check(
        runner._live({"dims": [1, 3], "strides": [99, 1]}) == ([1, 3], [0, 1]),
        "an extent-1 stride is ignored",
    )
    # golden.py budgets --vectors sample:N: every value of every knob at least once, then a seeded fill
    import golden

    vecs = [
        {"a": a_, "b": b_, "c": c_}
        for a_ in range(5)
        for b_ in ("x", "y", "z")
        for c_ in (1, 2, 4, 8, 16, 32, 64)
    ]
    pick = golden.stratified(vecs, 9, 1)
    seen = {(k, v) for i in pick for k, v in vecs[i].items()}
    want = {(k, v) for vec in vecs for k, v in vec.items()}
    check(
        len(pick) == 9 and seen == want and pick == sorted(pick),
        "golden.stratified: 9 of 105 vectors cover all %d knob values" % len(want),
    )
    check(
        golden.stratified(vecs, 9, 1) == pick
        and golden.stratified(vecs[:5], 9, 1) == list(range(5)),
        "golden.stratified: seeded (repeatable); all vectors when there are few",
    )
    # the conv references agree through the logical axes (the 2-D one is the 3-D one with D = T = 1)
    rng = np.random.default_rng(0)
    p2 = dict(
        N=1,
        C=4,
        H=5,
        W=6,
        K=4,
        G=2,
        R=3,
        S=2,
        pad_h=1,
        pad_w=0,
        stride_h=2,
        stride_w=1,
        dil_h=1,
        dil_w=2,
    )
    p2["P"], p2["Q"] = (5 + 2 - 2 - 1) // 2 + 1, (6 - 2 - 1) // 1 + 1
    x, w = rng.normal(size=(1, 4, 5, 6)), rng.normal(size=(4, 2, 3, 2))
    p3 = dict(p2, D=1, T=1, Z=1, pad_d=0, stride_d=1, dil_d=1)
    y2 = refs.conv2d_fwd({"x": x, "w": w}, p2)["y"]
    y3 = refs.conv3d_fwd({"x": x[:, :, None], "w": w[:, :, None]}, p3)["y"][:, :, 0]
    check(np.allclose(y2, y3), "conv2d_fwd and conv3d_fwd references agree")
    # The backward references are the forward's adjoints (the dot-product test):
    # <dy, fwd(x, w)> = <bwd_data(dy, w), x> = <bwd_weights(x, dy), w>.
    x3, w3 = x[:, :, None], w[:, :, None]
    dy3 = rng.normal(size=y3[:, :, None].shape)
    lhs = np.sum(dy3 * refs.conv3d_fwd({"x": x3, "w": w3}, p3)["y"])
    dx3 = refs.conv3d_bwd_data({"dy": dy3, "w": w3}, p3)["dx"]
    dw3 = refs.conv3d_bwd_weights({"x": x3, "dy": dy3}, p3)["dw"]
    check(
        dx3.shape == x3.shape and np.isclose(lhs, np.sum(dx3 * x3)),
        "conv3d_bwd_data is the forward's adjoint in x",
    )
    check(
        dw3.shape == w3.shape and np.isclose(lhs, np.sum(dw3 * w3)),
        "conv3d_bwd_weights is the forward's adjoint in w",
    )
    conv_ops(rng)
    # transpose, copy_nd, split_reduce and bf16x3_split references
    xt = rng.normal(size=(2, 3, 5))
    yt = refs.transpose({"x": xt}, {})["y"]
    check(
        yt.shape == (2, 5, 3) and yt[1, 4, 2] == xt[1, 2, 4],
        "transpose: y[b, c, r] = x[b, r, c]",
    )
    pr, yr = rng.normal(size=(5, 3, 4)), rng.normal(size=(3, 4))
    sr = refs.split_reduce(
        {"p": pr, "y": yr}, {"S": 5, "M": 3, "N": 4, "alpha": 0.5, "beta": 2.0}
    )["y"]
    check(
        np.allclose(sr, 0.5 * pr.sum(0) + 2.0 * yr),
        "split_reduce: alpha * sum + beta * y",
    )
    sr0 = refs.split_reduce(
        {"p": pr, "y": np.full((3, 4), np.nan)},
        {"S": 5, "M": 3, "N": 4, "alpha": 1.0, "beta": 0.0},
    )["y"]
    check(np.allclose(sr0, pr.sum(0)), "split_reduce: beta 0 does not read y")
    bits = np.array(
        [
            0x3F808000,
            0x3F818000,
            0x7F7FFFFF,
            0x7F800001,
            0x7FE00000,
            0xFF800000,
            0x04800800,
        ],
        dtype=np.uint32,
    )
    with np.errstate(invalid="ignore"):
        xs = bits.view(np.float32).astype(np.float64).reshape(1, 1, 7, 1)
    parts = refs.bf16x3_split({"a": xs, "b": xs}, {"pattern_a": 24, "pattern_b": 36})
    a3 = parts["a_split"].reshape(3, 7).astype(np.float32).view(np.uint32) >> 16
    want_hi = [0x3F80, 0x3F82, 0x7F80, 0x7FC0, 0x7FE0, 0xFF80, 0x0480]
    want_lo = [0x3B80, 0xBB80, 0xFF80, 0x0000, 0x0000, 0x0000, 0x0008]
    want_fin = [0x3F80, 0x3F82, 0x0000, 0x7FC0, 0x7FE0, 0x0000, 0x0480]
    check(
        list(a3[0]) == want_hi and list(a3[1]) == want_fin and list(a3[2]) == want_lo,
        "bf16x3_split: hi (ties to even, NaN kept, overflow to inf), hi' (inf zeroed), lo (f32 denormal kept)",
    )
    b3 = parts["b_split"].reshape(3, 7).astype(np.float32).view(np.uint32) >> 16
    check(
        list(b3[0]) == want_hi and list(b3[1]) == want_lo and list(b3[2]) == want_fin,
        "bf16x3_split: pattern [hi | lo | hi']",
    )
    # the tree check's drift guard: one mutation per rule
    rms = os.path.join(KERNELS, "rownorm")
    base = json.load(open(kdesc("rownorm")))
    for what, mut, run_file, needle in (
        ("a run file beside a library operation", lambda d: None, True, "restates it"),
        (
            "an operation in no library and no run file",
            lambda d: d["op"].update(name="nosuch"),
            False,
            "neither in the library",
        ),
        (
            "a binding reading an unknown role",
            lambda d: d["op"].update(bind={"rows": "nrows"}),
            False,
            "reads nrows",
        ),
        (
            "a pointer reading no tensor",
            lambda d: d["op"].update(bind={"gamma": "beta"}),
            False,
            "not a tensor of rmsnorm",
        ),
    ):
        with tempfile.TemporaryDirectory(prefix="jitkc-tree-") as td:
            d = json.loads(json.dumps(base))
            mut(d)
            json.dump(
                d, open(os.path.join(td, "rownorm.jitkcd.json"), "w", newline="\n")
            )
            shutil.copy(os.path.join(rms, d["kernel"]), td)
            if run_file:
                open(os.path.join(td, "rownorm.run.py"), "w", newline="\n").write(
                    "OP = 'norm'\n"
                )
            r = subprocess.run(
                [sys.executable, os.path.join(B, "tools", "check_kernel_tree.py"), td],
                capture_output=True,
                text=True,
            )
            check(
                r.returncode == 1 and needle in r.stdout,
                "tree check flags %s" % what
                + ("" if needle in r.stdout else ": " + r.stdout[-300:]),
            )
    # lock: an ancestor's lock is recognised (no self-deadlock under `flock ... jitkc-tools run`)
    probe = (
        "import sys; sys.path.insert(0, %r); from jitkc_run import lock; print(lock.held_by_ancestor(sys.argv[1]))"
        % os.path.join(B, "tools")
    )
    with tempfile.TemporaryDirectory(prefix="jitkc-lock-test-") as td:
        lk = os.path.join(td, "gpu.lock")
        open(lk, "w", newline="\n").close()
        if os.name != "nt":  # through /proc/locks: Linux only
            with lock.GpuLock(lk, verbose=False):
                r = subprocess.run(
                    [sys.executable, "-c", probe, lk], capture_output=True, text=True
                )
                check(
                    r.stdout.strip() == "True", "lock: held by an ancestor is detected"
                )
        else:
            print("SKIP lock: ancestor detection through /proc/locks (Linux-only)")
        # tools/gpu_lock.py (the ctest GPU wrapper where flock(1) is missing, e.g. Windows) marks it held
        r = subprocess.run(
            [sys.executable, GPU_LOCK, lk, sys.executable, "-c", probe, lk],
            capture_output=True,
            text=True,
        )
        check(
            r.stdout.strip() == "True",
            "lock: held by gpu_lock.py for its command is detected",
        )
        r = subprocess.run(
            [sys.executable, "-c", probe, lk], capture_output=True, text=True
        )
        check(r.stdout.strip() == "False", "lock: free lock is not 'held'")
        # JITKC_GPU_LOCK in the environment replaces the default lock path (a per-job lock on a shared node)
        dprobe = (
            "import sys; sys.path.insert(0, %r); from jitkc_run import lock; print(lock.DEFAULT)"
            % os.path.join(B, "tools")
        )
        envd = dict(os.environ, JITKC_GPU_LOCK=lk)
        r = subprocess.run(
            [sys.executable, "-c", dprobe], capture_output=True, text=True, env=envd
        )
        check(r.stdout.strip() == lk, "lock: JITKC_GPU_LOCK overrides the default path")
        envd.pop("JITKC_GPU_LOCK")
        r = subprocess.run(
            [sys.executable, "-c", dprobe], capture_output=True, text=True, env=envd
        )
        check(
            r.stdout.strip() != lk and r.stdout.strip().endswith("jitkc-gpu.lock"),
            "lock: without JITKC_GPU_LOCK the default path stays",
        )


def conv_direct(x, w, p):
    """conv_fprop by its definition, one output element at a time with Python int indices: the oracle the
    vectorized references are checked against (every option: groups, pre/post padding, stride, dilation, mode).
    """
    N, C, D, H, W = x.shape
    K, Cg, T, R, S = w.shape
    Kg = K // p["G"]
    y = np.zeros((N, K, p["Z"], p["P"], p["Q"]))
    flip = p["conv_mode"] == "CONVOLUTION"
    for n, k, z, pp, q in np.ndindex(*y.shape):
        acc = 0.0
        for c, t, r, s in np.ndindex(Cg, T, R, S):
            tt, rr, ss = (T - 1 - t, R - 1 - r, S - 1 - s) if flip else (t, r, s)
            i = (
                z * p["stride_d"] + t * p["dil_d"] - p["pre_pad_d"],
                pp * p["stride_h"] + r * p["dil_h"] - p["pre_pad_h"],
                q * p["stride_w"] + s * p["dil_w"] - p["pre_pad_w"],
            )
            if all(0 <= v < e for v, e in zip(i, (D, H, W))):
                acc += x[(n, (k // Kg) * Cg + c) + i] * w[k, c, tt, rr, ss]
        y[n, k, z, pp, q] = acc
    return y


def conv_ops(rng):
    """The conv_fprop / conv_dgrad / conv_wgrad operations: references against the definition, the adjoint
    identities over every smoke problem (every option), torch where importable, and problem completion.
    """
    f, dg, wg = (
        ops.load_library_op(n) for n in ("conv_fprop", "conv_dgrad", "conv_wgrad")
    )
    shape = lambda op, role, p: tuple(  # noqa: E731
        int(expr.evaluate(e, p)) for e in op.tensors[role]["dims"]
    )
    try:
        import torch
    except ImportError:
        torch = None
        print("SKIP conv torch references against f64 (torch is not importable)")
    modes, ranks = set(), set()
    for i, sm in enumerate(f.smokes):
        p = f.complete(sm)
        modes.add(p["conv_mode"])
        ranks.add(p["spatial_dims"])
        x, w = rng.normal(size=shape(f, "x", p)), rng.normal(size=shape(f, "w", p))
        dy = rng.normal(size=shape(f, "y", p))
        y = refs.conv_fprop({"x": x, "w": w}, p)["y"]
        dx = refs.conv_dgrad({"dy": dy, "w": w}, dg.complete(sm))["dx"]
        dw = refs.conv_wgrad({"x": x, "dy": dy}, wg.complete(sm))["dw"]
        lhs = np.sum(dy * y)
        what = "conv smoke %d (%d-D, %s, G %d)" % (
            i,
            p["spatial_dims"],
            p["conv_mode"],
            p["G"],
        )
        if (
            i < 3 or p["spatial_dims"] != 3
        ):  # the definition is slow; the 3-D ones go through the adjoints
            check(np.allclose(y, conv_direct(x, w, p)), what + ": fprop = definition")
        check(
            dx.shape == x.shape and np.isclose(lhs, np.sum(dx * x)),
            what + ": dgrad is fprop's adjoint in x",
        )
        check(
            dw.shape == w.shape and np.isclose(lhs, np.sum(dw * w)),
            what + ": wgrad is fprop's adjoint in w",
        )
        if torch is not None:
            tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
            yt = refs.conv_fprop_torch({"x": tt(x), "w": tt(w)}, p, torch)["y"]
            dxt = refs.conv_dgrad_torch({"dy": tt(dy), "w": tt(w)}, p, torch)["dx"]
            dwt = refs.conv_wgrad_torch({"x": tt(x), "dy": tt(dy)}, p, torch)["dw"]
            check(
                np.allclose(y, yt.numpy())
                and np.allclose(dx, dxt.numpy())
                and np.allclose(dw, dwt.numpy()),
                what + ": torch references agree",
            )
    check(
        modes == {"CROSS_CORRELATION", "CONVOLUTION"} and ranks == {1, 2, 3},
        "conv smoke problems cover both modes and ranks 1-3",
    )
    # the symmetric operations are the generic references with their roles mapped
    p = f.complete(f.smokes[1])
    p3 = dict(p, conv_mode="CROSS_CORRELATION")
    for a in "dhw":
        p3["post_pad_" + a] = p3["pre_pad_" + a]
    p3 = f.complete({k: v for k, v in p3.items() if k not in ("Z", "P", "Q")})
    x, w = rng.normal(size=shape(f, "x", p3)), rng.normal(size=shape(f, "w", p3))
    old = dict(p3, **{"pad_" + a: p3["pre_pad_" + a] for a in "dhw"})
    check(
        np.allclose(
            refs.conv3d_fwd({"x": x, "w": w}, old)["y"],
            refs.conv_fprop({"x": x, "w": w}, p3)["y"],
        ),
        "conv3d_fwd is conv_fprop with symmetric padding",
    )
    # completion: named layouts, explicit strides, defaults and rejections
    p = f.complete(dict(f.smokes[0], x_layout="NCHW", w_layout="KCRS"))
    check(
        [p["x_s" + a] for a in "ncdhw"] == [32 * 28 * 28, 28 * 28, 28 * 28, 28, 1]
        and [p["w_s" + a] for a in "kcdhw"] == [32 * 9, 9, 9, 3, 1]
        and [p["y_s" + a] for a in "nkzpq"]
        == [28 * 28 * 64, 1, 28 * 28 * 64, 28 * 64, 64]
        and p["post_pad_h"] == 1
        and p["conv_mode"] == "CROSS_CORRELATION"
        and p["compute_type"] == "FLOAT",
        "conv_fprop completes NCHW/KCRS strides, default NHWC output, symmetric post padding",
    )
    for what, change, needle in (
        ("a layout of another rank", {"x_layout": "NCDHW"}, "needs spatial_dims == 3"),
        ("an unknown conv mode", {"conv_mode": "FLIP"}, "is not one of"),
        ("groups not dividing C", {"G": 3}, "C % G == 0"),
        ("a 2-D problem with depth padding", {"pre_pad_d": 1}, "spatial_dims == 3 or"),
        ("part of a tensor's strides", {"x_sn": 7}, "give every stride of x or none"),
        (
            "overlapping output strides",
            dict(("y_s" + a, 1) for a in "nkzpq"),
            "give some elements one address",
        ),
        ("a negative stride", dict(("x_s" + a, -1) for a in "ncdhw"), "negative"),
    ):
        try:
            f.complete(dict(f.smokes[0], **change))
            check(False, "conv_fprop rejects " + what)
        except (ops.OpError, expr.ExprError) as e:
            check(needle in str(e), "conv_fprop rejects %s (%s)" % (what, e))
    # an input view may broadcast (stride 0 on an axis of extent > 1); an output may not
    p = f.complete(
        dict(f.smokes[0], **{"x_s" + a: s for a, s in zip("ncdhw", (0, 1, 0, 0, 0))})
    )
    check(p["x_sn"] == 0, "conv_fprop takes a broadcasting input view")
    # past 2^31 elements: completion and references index with Python ints / int64
    big = f.complete(dict(f.smokes[0], N=4096, C=64, H=128, W=128, K=8))
    check(
        big["x_sn"] * big["N"] > 2**31 and isinstance(big["x_sn"], int),
        "conv_fprop strides past 2^31 elements stay exact",
    )
    # the HALF compute type selects the f16-accumulation tolerance row
    t16, _ = oracle.tolerance("dot", "f16", acc="f16")
    t32, _ = oracle.tolerance("dot", "f16", acc="f32")
    check(
        expr.evaluate(f.tensors["y"]["acc"], dict(compute_type="HALF")) == "f16"
        and t16 > t32
        and oracle.tolerance("dot", "f16")[1]["acc"] == "f32",
        "conv_fprop HALF compute: acc f16 row; no acc still the f32 row",
    )


def golden_failures(build):
    """golden.py names the compile diagnostic of a kernel that does not compile, never a line of the CLI's JSON
    or of the stderr text around it."""
    import golden

    diag = {
        "diagnostic": "unknown target 'gfx9999'",
        "ok": False,
        "stage": "compile",
        "status": "unsupported",
    }
    pretty = json.dumps(diag, indent=2)
    for what, stdout, stderr, want in (
        ("the CLI's JSON", pretty, "", "compile/unsupported: unknown target 'gfx9999'"),
        (
            "a warning line before the JSON and a stderr line",
            "jitkc: warning: stale worker\n" + pretty,
            "jitkc: JIT unavailable\n",
            "compile/unsupported: unknown target 'gfx9999'",
        ),
        (
            "no JSON: the last stderr line",
            "",
            "first\nworker crashed\n\n",
            "worker crashed",
        ),
        ("nothing at all", "", "", "compile failed rc=3"),
    ):
        got = golden.compile_failure(golden.compile_result(stdout), stderr, 3)
        check(got == want, "golden.py reports %s as %r (got %r)" % (what, want, got))
    with tempfile.TemporaryDirectory(prefix="jitkc-golden-") as tmp:
        got = golden.measure(build, kdesc("vadd"), "gfx9999", tmp)
    check(
        got.get("unsupported", "").startswith(
            "compile/unsupported: unknown target 'gfx9999'"
        ),
        "golden.py measure reports the compile diagnostic (%r)" % got,
    )
    env = dict(
        os.environ,
        JITKC_WORKER_PATH=os.path.join(tempfile.gettempdir(), "no-such-worker"),
    )
    with tempfile.TemporaryDirectory(prefix="jitkc-golden-") as tmp:
        r = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, json; sys.path.insert(0, %r); import golden; "
                "print(json.dumps(golden.measure(%r, %r, 'gfx942', %r)))"
                % (os.path.join(B, "tools"), build, kdesc("vadd"), tmp),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
    res = json.loads(r.stdout or "{}")
    got = res.get("error", "")
    check(
        "JIT unavailable" in got
        and not got.startswith("{")
        and "unsupported" not in res,
        "golden.py measure without a worker is an error, not a decline, and names the reason (%r)"
        % res,
    )


def kernel_lets(build):
    """Descriptor lets marked for the kernel: an i32 and an i64 kernel argument the host evaluates when it
    packs the arguments (letarg), and the rejections around them."""
    from jitkc_run import capi
    import struct

    api = capi.Api(build)
    try:
        k = api.load(kdesc("letarg"))
        lets = {l["name"]: l.get("kernel") for l in k.schema["let"]}
        check(
            lets == {"scale": "i32", "span": "i64", "blocks": None},
            "schema: lets carry their kernel type (%s)" % lets,
        )
        art = k.compile(k.knobs({}), "gfx942")
        params = {p["name"]: p for p in art.meta["params"]}
        check(
            params["scale"].get("let")
            and params["span"].get("let")
            and "blocks" not in params,
            "artifact params: the kernel lets are arguments marked let; a host-only let is not",
        )
        n = 1003
        kargs, grid, _, _ = art.bind({"x": 1 << 24, "y": 2 << 24}, {"n": n})
        scale = struct.unpack_from("<i", kargs, params["scale"]["offset"])[0]
        span = struct.unpack_from("<q", kargs, params["span"]["offset"])[0]
        check(
            scale == n % 7 + 1
            and span == n * 3000000007
            and list(grid)[0] == -(-n // 256),
            "kernargs: scale %d, span %d (past 2^31), grid %s"
            % (scale, span, list(grid)),
        )
        text = json.load(open(kdesc("letarg")))
        src = open(os.path.join(KERNELS, "letarg", "letarg.jitkc")).read()
        for what, mut, ksrc, needle in (
            (
                "a kernel let of a non-integer type",
                lambda d: d["let"].update(scale={"expr": "1", "kernel": "f32"}),
                src,
                'kernel must be "i32" or "i64"',
            ),
            (
                "an unknown key in an object let",
                lambda d: d["let"].update(scale={"expr": "1", "kernal": "i32"}),
                src,
                "unknown key 'kernal'",
            ),
            (
                "jitkc.let of a let not marked for the kernel",
                lambda d: None,
                src.replace('jitkc.let("scale")', 'jitkc.let("blocks")'),
                "not a let marked for the kernel",
            ),
        ):
            d = json.loads(json.dumps(text))
            mut(d)
            try:
                kk = api.load_text(json.dumps(d), ksrc)
                kk.compile(kk.knobs({}), "gfx942")
                check(False, "rejects " + what)
            except capi.JitkcError as e:
                check(needle in e.message, "rejects %s (%s)" % (what, e.message[:160]))
        d = json.loads(json.dumps(text))
        d["let"]["scale"] = {"expr": "n * 3000000000", "kernel": "i32"}
        kk = api.load_text(json.dumps(d), src)
        a2 = kk.compile(kk.knobs({}), "gfx942")
        try:
            a2.bind({"x": 1 << 24, "y": 2 << 24}, {"n": n})
            check(False, "a kernel let past its i32 is refused")
        except capi.JitkcError as e:
            check(
                "does not fit" in e.message,
                "a kernel let past its i32 is refused (%s)" % e.message,
            )
    finally:
        api.close()


def cli(build):
    """Every rejection happens before the GPU: run them while another process holds the lock."""
    golden_failures(build)
    kernel_lets(build)
    lk = tempfile.mktemp(prefix="jitkc-lock-cli-")
    open(lk, "w", newline="\n").close()
    # flock (Windows: gpu_lock.py, the same lock jitkc-tools run takes there) holds the lock for its child; own process
    # group + no inherited pipes, so killing the group leaves nothing behind that keeps ctest's output pipe open
    if os.name == "nt":
        holder = subprocess.Popen(
            [
                sys.executable,
                GPU_LOCK,
                lk,
                sys.executable,
                "-c",
                "import time; time.sleep(600)",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    else:
        holder = subprocess.Popen(
            ["flock", lk, "sleep", "600"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    time.sleep(0.3 if os.name != "nt" else 1.0)
    # a kernel without an operation and with a kernel run spec that misses a tensor; one naming no known operation
    specdir = tempfile.mkdtemp(prefix="jitkc-specs-")
    d = json.load(open(kdesc("vadd")))
    d["kernel"] = os.path.join(KERNELS, "vadd", "vadd.jitkc")
    d.pop("op")
    for p in d["params"]:
        p.pop("tensor", None)
    shutil.copy(os.path.join(KERNELS, "vadd", "vadd.jitkc"), specdir)
    d["kernel"] = "vadd.jitkc"
    json.dump(d, open(os.path.join(specdir, "vadd.jitkcd.json"), "w", newline="\n"))
    open(os.path.join(specdir, "vadd.run.py"), "w", newline="\n").write(
        'OP = "elementwise"\nPROBLEM = {"n": 64}\nTENSORS = {"a": "n", "b": "n"}\n'
        'def reference(t, p, k):\n    return {"c": t["a"] + t["b"]}\n'
    )
    d["name"] = "nosuch"
    d["op"] = {"name": "nosuch_op"}
    shutil.copy(
        os.path.join(KERNELS, "vadd", "vadd.jitkc"),
        os.path.join(specdir, "nosuch.jitkc"),
    )
    src = (
        open(os.path.join(specdir, "nosuch.jitkc"))
        .read()
        .replace("kernel: vadd", "kernel: nosuch")
    )
    # Kernel files are LF (part of the content key); text mode would write CRLF on Windows.
    open(os.path.join(specdir, "nosuch.jitkc"), "w", newline="\n").write(src)
    d["kernel"] = "nosuch.jitkc"
    json.dump(d, open(os.path.join(specdir, "nosuch.jitkcd.json"), "w", newline="\n"))
    # stencil2d (channels-last 2-D only) bound to conv_fprop: its 4-D tensors as the operation's 5-D ones
    d = json.load(open(kdesc("stencil2d")))
    shutil.copy(os.path.join(KERNELS, "stencil2d", d["kernel"]), specdir)
    five = {
        "x": (["N", "C", "1", "H", "W"], ["H * W * C", "1", "0", "W * C", "C"]),
        "w": (["K", "C", "1", "R", "S"], ["R * S * C", "1", "0", "S * C", "C"]),
        "y": (["N", "K", "1", "P", "Q"], ["P * Q * K", "1", "0", "Q * K", "K"]),
    }
    for prm in d["params"]:
        if prm["name"] in five:
            prm["tensor"] = dict(zip(("dims", "strides"), five[prm["name"]]))
    d["op"] = {
        "name": "conv_fprop",
        "bind": {
            "R": "R",
            "S": "S",
            "stride": "stride_h",
            "pad": "pre_pad_h",
            "dil": "dil_h",
        },
        "require": [
            "spatial_dims == 2",
            "G == 1",
            'conv_mode == "CROSS_CORRELATION"',
            'compute_type == "FLOAT"',
            "stride_w == stride_h",
            "dil_w == dil_h",
            "pre_pad_w == pre_pad_h",
            "post_pad_h == pre_pad_h",
            "post_pad_w == pre_pad_h",
        ],
    }
    conv_desc = os.path.join(specdir, "stencil2d.jitkcd.json")
    json.dump(d, open(conv_desc, "w", newline="\n"))
    try:
        cases = [
            (
                "unknown knob",
                ["--knobs", '{"vecc": 2}', kdesc("rownorm")],
                "validate",
                "knobs",
                "unknown knob",
            ),
            (
                "knob outside its domain",
                ["--knobs", '{"vec": 3}', kdesc("rownorm")],
                "validate",
                "knobs",
                "domain",
            ),
            (
                "constraint (f32 needs vec <= 4)",
                ["--knobs", '{"dtype": "f32", "vec": 8}', kdesc("rownorm")],
                "validate",
                "constraints",
                "constraint",
            ),
            (
                "applicability (cols % vec)",
                [
                    "--problem",
                    '{"cols": 4098}',
                    "--knobs",
                    '{"vec": 4}',
                    kdesc("rownorm"),
                ],
                "validate",
                "applicability",
                "cols % vec",
            ),
            (
                "param fact (rows >= 1)",
                ["--problem", '{"rows": 0}', kdesc("rownorm")],
                "validate",
                "applicability",
                "rows >= 1",
            ),
            (
                "unknown target",
                ["--target", "gfx9999", kdesc("rownorm")],
                "validate",
                "target",
                "gfx9999",
            ),
            (
                "missing tensor shape (kernel run spec)",
                [os.path.join(specdir, "vadd.jitkcd.json")],
                "validate",
                "tensors",
                "no shape for pointer param 'c'",
            ),
            (
                "operation: a knob the problem contradicts",
                [
                    "--knobs",
                    '{"causal": true}',
                    "--problem",
                    '{"causal": false}',
                    kdesc("rowsoftmax"),
                ],
                "validate",
                "operation",
                "needs causal = false",
            ),
            (
                "operation: a require that does not hold",
                ["--problem", '{"G": 2, "C": 64, "K": 64}', kdesc("stencil2d")],
                "validate",
                "operation",
                "only when: G == 1",
            ),
            (
                "conv_fprop: a layout the kernel does not address",
                ["--problem", '{"x_layout": "NCHW"}', conv_desc],
                "validate",
                "tensors",
                "addresses x with strides",
            ),
            (
                "conv_fprop: padded strides the kernel does not address",
                [
                    "--problem",
                    json.dumps(
                        dict(
                            zip(
                                ("y_sn", "y_sk", "y_sz", "y_sp", "y_sq"),
                                (2**20, 1, 0, 2**12, 64),
                            )
                        )
                    ),
                    conv_desc,
                ],
                "validate",
                "tensors",
                "addresses y with strides",
            ),
            (
                "conv_fprop: a conv mode the kernel declines",
                ["--problem", '{"conv_mode": "CONVOLUTION"}', conv_desc],
                "validate",
                "operation",
                'only when: conv_mode == "CROSS_CORRELATION"',
            ),
            (
                "conv_fprop: asymmetric padding the kernel declines",
                ["--problem", '{"pre_pad_w": 1, "post_pad_w": 2}', conv_desc],
                "validate",
                "operation",
                "only when: post_pad_w == pre_pad_h",
            ),
            (
                "conv_fprop: an enum value outside the operation",
                ["--problem", '{"compute_type": "DOUBLE"}', conv_desc],
                "validate",
                "problem",
                "is not one of",
            ),
            (
                "operation: not in the library and no run file",
                [os.path.join(specdir, "nosuch.jitkcd.json")],
                "validate",
                "operation",
                "neither in the library",
            ),
            (
                "operation: --tensors on a kernel with an operation",
                ["--tensors", '{"c": "n"}', kdesc("vadd")],
                "validate",
                "operation",
                "apply to a kernel without an operation",
            ),
            (
                "operation: a role with no value",
                ["--problem", '{"n": null}', kdesc("vadd")],
                "validate",
                "problem",
                "no value for role(s) n of add",
            ),
            (
                "no reference and no oracle",
                [os.path.join(KERNELS, "rows_bwd", "rows_bwd_reduce.jitkcd.json")],
                "validate",
                None,
                "",
            ),
            (
                "unknown --check",
                ["--check", "magic", kdesc("vadd")],
                "validate",
                "oracle",
                "unknown --check",
            ),
            (
                "fusion: undeclared hook",
                [
                    "--fusion",
                    '{"schema":"jitkc.fusion/v0","hooks":{"zz":[{"op":"relu"}]}}',
                    kdesc("rownorm"),
                ],
                "compile",
                "compile",
                "zz",
            ),
            (
                "fusion: by-value param without a value",
                [
                    "--fusion",
                    '{"schema":"jitkc.fusion/v0","params":[{"name":"al","type":"f32"}],"hooks":{"y":[{"op":"elu","alpha":{"param":"al"}}]}}',
                    kdesc("rownorm"),
                ],
                "validate",
                "problem",
                "al",
            ),
            (
                "artifact oracle without files",
                ["--check", "artifact:/nonexistent/x", kdesc("vadd")],
                "validate",
                "oracle",
                "nonexistent",
            ),
        ]
        for what, args, phase, stage, needle in cases:
            code, rec, dt = jitkc_tools_run(build, *args, lock_path=lk, timeout=120)
            e = rec.get("error", {})
            ok = (
                code == 2
                and e.get("phase") == phase
                and (stage is None or e.get("stage") == stage)
                and needle in e.get("message", "")
                and dt < 60
            )
            check(
                ok,
                "rejected before the GPU lock: %s (%.1f s) %s"
                % (what, dt, "" if ok else json.dumps(rec)[:400]),
            )
        # dry runs (validate + compile + bind, no GPU) for every test kernel jitkc-tools run can check: on
        # gfx1151, or on gfx942 for a kernel whose constraints decline gfx1151 (an MFMA-only kernel)
        for desc in ops.runnable_under([KERNELS]):
            name = os.path.basename(desc)[: -len(".jitkcd.json")]
            tgt = "gfx1151"
            code, rec, dt = jitkc_tools_run(
                build, "--target", tgt, desc, "--dry-run", lock_path=lk
            )
            err = rec.get("error") or {}
            if code != 0 and err.get("stage") == "constraints":
                tgt = "gfx942"
                code, rec, dt = jitkc_tools_run(
                    build, "--target", tgt, desc, "--dry-run", lock_path=lk
                )
            check(
                code == 0 and rec.get("phase") == "compiled",
                "dry run %s on %s (%.1f s) %s"
                % (name, tgt, dt, "" if code == 0 else json.dumps(rec.get("error"))),
            )
        # a kernel bound to conv_fprop: the default (channels-last) problem, and the same strides given explicitly
        for what, prob in (
            ("default layouts", {}),
            (
                "explicit channels-last strides",
                dict(
                    zip(
                        ("x_sn", "x_sc", "x_sd", "x_sh", "x_sw"), (25088, 1, 7, 896, 32)
                    )
                ),
            ),
        ):
            code, rec, dt = jitkc_tools_run(
                build,
                "--target",
                "gfx1151",
                conv_desc,
                "--problem",
                json.dumps(prob),
                "--dry-run",
                lock_path=lk,
            )
            check(
                code == 0 and rec.get("phase") == "compiled",
                "dry run stencil2d as conv_fprop, %s (%.1f s) %s"
                % (what, dt, "" if code == 0 else json.dumps(rec.get("error"))),
            )
        # the fused stencil2d runs of the GPU suite (FUSION_CASES): every chain compiles and binds
        for what, args in fusion_runs():
            code, rec, dt = jitkc_tools_run(
                build, "--target", "gfx1151", *args, "--dry-run", lock_path=lk
            )
            check(
                code == 0 and rec.get("phase") == "compiled",
                "dry run %s (%.1f s) %s"
                % (what, dt, "" if code == 0 else json.dumps(rec.get("error"))),
            )
        code, rec, _ = jitkc_tools_run(
            build, kdesc("vadd"), "--validate-only", lock_path=lk
        )
        check(
            code == 0 and rec.get("phase") == "validated" and "key" not in rec,
            "--validate-only stops before compile",
        )
        # repro bundle on failure
        with tempfile.TemporaryDirectory(prefix="jitkc-repro-") as d:
            code, rec, _ = jitkc_tools_run(
                build,
                "--knobs",
                '{"vec": 3}',
                kdesc("rownorm"),
                "--repro",
                d,
                lock_path=lk,
            )
            files = sorted(os.listdir(d))
            check(
                code == 2
                and "repro.sh" in files
                and "rownorm.jitkc" in files
                and "rownorm.jitkcd.json" in files
                and "args.json" in files,
                "--repro writes descriptor, kernel, args and repro.sh (%s)" % files,
            )
            if os.name != "nt":  # repro.sh is a POSIX shell script
                r = subprocess.run(
                    [
                        "sh",
                        os.path.join(d, "repro.sh"),
                        "--build",
                        build,
                        "--lock-path",
                        lk,
                    ],
                    capture_output=True,
                    text=True,
                )
                check(
                    r.returncode == 2 and "domain" in r.stdout,
                    "repro.sh reproduces the failure",
                )
            else:
                print(
                    "SKIP repro.sh reproduces the failure (POSIX shell script; Linux-only)"
                )
    finally:
        if os.name == "nt":
            # the holder's command too: taskkill /T ends the process tree
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(holder.pid)], capture_output=True
            )
        else:
            os.killpg(holder.pid, signal.SIGKILL)
        holder.wait()
        os.unlink(lk)


# ------------------------------------------------------------------------------------------- gpu
# The fusion vocabulary on a test kernel: stencil2d (a direct 2-D convolution with prologue hook x on its input, vector
# axis c, and epilogue hook y on its output) under one chain per case, against the reference jitkc-tools run builds
# from the same request (tools/jitkc_run/fusion.py: the chains at the hooks' compute type, with the kernel's
# rounding). Together they cover every activation and its attributes (constants and a by-value param), the binary
# ops with every operand form (constant, by-value scalar, per-channel tensor, device scalar, a residual indexed by
# several coordinates with stride params and a padded channel pitch, the reversed form), and prologues: a per-channel
# tensor on the vector axis and f(0) != 0 on the padded input, which the hook's valid handling keeps zero.
FUSION_PROBLEM = {"N": 2, "H": 9, "W": 9, "C": 8, "K": 16}
FUSION_CASES = [
    (
        "activations: relu lo / hi / slope",
        {"y": [{"op": "relu", "lo": -0.5, "hi": 2.0, "slope": 0.1}]},
        [],
        {},
    ),
    (
        "activations: relu lo from a by-value param",
        {"y": [{"op": "relu", "lo": {"param": "lo"}}]},
        [{"name": "lo", "type": "f32"}],
        {"lo": -0.25},
    ),
    (
        "activations: elu, gelu (erf)",
        {"y": [{"op": "elu", "alpha": 0.5}, {"op": "gelu_erf"}]},
        [],
        {},
    ),
    (
        "activations: softplus, swish",
        {"y": [{"op": "softplus", "beta": 2.0}, {"op": "swish", "beta": 1.5}]},
        [],
        {},
    ),
    (
        "activations: sigmoid, tanh, gelu (tanh), clamp",
        {
            "y": [
                {"op": "sigmoid"},
                {"op": "tanh"},
                {"op": "gelu_tanh"},
                {"op": "clamp", "lo": -1.0, "hi": 1.5},
            ]
        },
        [],
        {},
    ),
    (
        "operands: bias[k], residual {n,p,q,k}, device scalar, reversed by-value sub, constant div",
        {
            "y": [
                {"op": "add", "rhs": {"param": "bias", "index": ["k"]}},
                {
                    "op": "add",
                    "rhs": {
                        "param": "r",
                        "index": ["n", "p", "q", "k"],
                        "strides": ["rs_n", "rs_p", "rs_q", 1],
                    },
                },
                {"op": "mul", "rhs": {"param": "s", "index": []}},
                {"op": "sub", "rhs": {"param": "sb"}, "reverse": True},
                {"op": "div", "rhs": 3.0},
            ]
        },
        [
            {"name": "bias", "type": "ptr<f32,global>"},
            {"name": "r", "type": "ptr<f16,global>"},
            {"name": "s", "type": "ptr<f32,global>"},
            {"name": "rs_n", "type": "i32"},
            {"name": "rs_p", "type": "i32"},
            {"name": "rs_q", "type": "i32"},
            {"name": "sb", "type": "f32"},
        ],
        # P = Q = 9 output positions, K = 16 channels at a pitch of 20
        {"rs_n": 1620, "rs_p": 180, "rs_q": 20, "sb": 0.5},
    ),
    (
        "prologue: per-channel scale on the vector axis, add 1 (padding stays zero); relu",
        {
            "x": [
                {"op": "mul", "rhs": {"param": "xs", "index": ["c"]}},
                {"op": "add", "rhs": 1.0},
            ],
            "y": [{"op": "relu"}],
        },
        [{"name": "xs", "type": "ptr<f32,global>"}],
        {},
    ),
]


def fusion_runs():
    """(what, jitkc-tools run arguments) for each of FUSION_CASES, on stencil2d's default knobs (f16, 3 x 3, pad 1)."""
    out = []
    for what, hooks, params, values in FUSION_CASES:
        request = {"schema": "jitkc.fusion/v0", "hooks": hooks}
        if params:
            request["params"] = params
        out.append(
            (
                "fusion on stencil2d f16, " + what,
                [
                    kdesc("stencil2d"),
                    "--problem",
                    json.dumps(dict(FUSION_PROBLEM, **values)),
                    "--fusion",
                    json.dumps(request),
                ],
            )
        )
    return out


def gpu(build, target):
    runs = [
        ("pointwise: vadd f32", [kdesc("vadd"), "--problem", '{"n": 1000003}']),
        ("descriptor lets read by kernel code: letarg", [kdesc("letarg")]),
        (
            "rowwise: rownorm bf16, fused per-col scale + relu",
            [
                kdesc("rownorm"),
                "--knobs",
                '{"dtype":"bf16","vec":8}',
                "--problem",
                '{"rows": 33, "cols": 1032}',
                "--fusion",
                '{"schema":"jitkc.fusion/v0","params":[{"name":"s","type":"ptr<f32,global>"}],'
                '"hooks":{"y":[{"op":"mul","rhs":{"param":"s","index":["col"]}},{"op":"relu"}]}}',
            ],
        ),
        (
            "rowwise: rowsoftmax causal f16",
            [
                kdesc("rowsoftmax"),
                "--knobs",
                '{"causal": true}',
                "--problem",
                '{"rows": 96, "cols": 2048, "q_len": 48}',
            ],
        ),
        (
            "rowwise: rownorm f16 vs variant",
            [kdesc("rownorm"), "--check", 'variant:{"block":128,"vec":2}'],
        ),
        (
            "stencil: stencil2d f32 stride 2",
            [kdesc("stencil2d"), "--knobs", '{"dtype":"f32","stride":2,"vec":1}'],
        ),
        (
            "timed: rownorm f16 4096 x 4096",
            [
                kdesc("rownorm"),
                "--problem",
                '{"rows": 4096, "cols": 4096}',
                "--time",
                "--rounds",
                "3",
            ],
        ),
    ]
    runs += fusion_runs()
    for what, args in runs:
        code, rec, dt = jitkc_tools_run(build, "--target", target, *args, timeout=900)
        outs = rec.get("check", {}).get("outputs", {})
        summary = ", ".join(
            "%s %.2e/%s"
            % (
                n,
                o.get("max_err", -1),
                (
                    ("%.2e" % o["budget"]["limit"])
                    if "budget" in o
                    else "bits=%s" % o.get("bit_diffs")
                ),
            )
            for n, o in outs.items()
        )
        t = rec.get("time", {}).get("candidate")
        extra = (
            " | %.1f us, %s TFLOP/s" % (t["median_us"], t.get("tflop_per_s"))
            if t
            else ""
        )
        check(
            code == 0 and rec.get("ok"),
            "%s: %s%s (%.1f s, lock wait %s s) %s"
            % (
                what,
                summary,
                extra,
                dt,
                rec.get("gpu_lock", {}).get("wait_s"),
                "" if code == 0 else json.dumps(rec.get("error")),
            ),
        )


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    if "--gpu" in sys.argv:
        gpu(build, sys.argv[sys.argv.index("--gpu") + 1])
    else:
        unit()
        cli(build)
    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
