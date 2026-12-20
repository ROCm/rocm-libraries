# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Whole-kernel A/B of one catalog instance: base against head, one process.

Confirmation that a part which got faster made the whole kernel faster. One
instance, one shape, no sweep::

    python -m benchmarks.common.conv_blocks ab --instance ID --base REF -o OUT

Two steps, as in :mod:`benchmarks.common.attention_dense_strided_ab`:

1. **Export**, one subprocess per tree (the base revision in a temporary
   worktree outside the repository; the head is this tree, or ``--head REF``
   in a second worktree). The subprocess imports that tree's ``rocke``,
   ``kernels``, ``dispatch`` and ``builders``, and this checkout's instance
   harness (:mod:`builders.common.conv_instances`, bound by path so a tree
   that predates it is served too). It pins the instance, builds and compiles
   every kernel of its launch plan for the shape and writes the code objects
   with the plan: per step the grid, block, signature and kernarg values,
   each pointer recorded as (buffer, byte offset). No device is asked.
2. **Time**, this process. One set of input buffers from a fixed seed; per
   arm its own output and scratch. Arms: ``base``, ``head`` and ``control``
   (the base's code objects loaded a second time). Every arm is checked
   against the float64 CPU reference before and after the timing: each
   output element within its own error bound, computed from that arm's own
   launch plan (:func:`arm_bound`,
   :func:`builders.common.conv_instances.compare_to_bound`), or, where the
   harness has no such bound (fp32 and tf32 inputs), peak-relative error
   below :data:`TOLERANCE` (:func:`builders.common.conv_instances.compare`).
   Then the arms are timed in mirrored rounds with
   :func:`rocke.runtime.time_launches`, one sample being the whole launch
   plan repeated back to back. The verdict is
   :func:`benchmarks.common.conv_blocks.stats.ab_verdict` on the per-round
   ``t_head / t_base`` against the control's noise band.

The default shape is derived from the instance (:func:`default_shape`):
the smallest shape it accepts that spans several workgroups, grown along
the reduction first so the kernel's main loop, not its prologue and
epilogue, is what a launch spends its time in.

Measured times are printed and written to the output directory only.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import stats
from .export import base_worktree, rocke_root_of, tree_identity

__all__ = [
    "MANIFEST",
    "RESULT",
    "TARGET_MACS",
    "TOLERANCE",
    "arm_bound",
    "bitwise_gate",
    "default_shape",
    "export_instance",
    "export_main",
    "mutual_difference",
    "run_ab",
    "shape_from_text",
]

MANIFEST = "instance.json"
RESULT = "conv_ab.json"

#: Peak-relative error bound of the numeric gate where the harness has no
#: per-element bound (fp32 and tf32 inputs), the bound of the conv
#: ``--verify`` drivers.
TOLERANCE = 5e-2

# Reduction extent (filter taps times channels per group) the default shape
# grows to first, where the instance admits it: enough K tiles that the main
# loop outweighs the prologue and the epilogue of a workgroup.
MAIN_LOOP_REDUCTION = 1024

# Multiply-accumulates the default shape then grows to: a launch long enough
# that the device, not the launch, sets its time, and a CPU reference that
# still takes seconds.
TARGET_MACS = 1 << 36

# Caps of the growth, per extent.
_GROW_CAPS = {"cpg": 1024, "kpg": 256, "Hi": 128, "Wi": 128, "N": 64, "G": 1024}

# Distinct made-up addresses, one per buffer, so a pointer kernarg is
# recognisable in the values the plan computes.
_SENTINEL_BASE = 0x7000_0000_0000_0000
_SENTINEL_SPAN = 1 << 40

_PACKAGE_DIR = Path(__file__).resolve().parent
_PACKAGE = "benchmarks.common.conv_blocks"
_HARNESS = "builders.common.conv_instances"

# ``python -c`` body of an export: argv = rocke root of the tree, this
# package's directory, the instance harness file, then the export arguments.
_BOOTSTRAP = """
import importlib.util, sys
rocke_root, package_dir, package, harness_file, harness = sys.argv[1:6]
sys.path[:0] = [rocke_root + "/platform/python", rocke_root + "/library"]
def bind(name, path, search=None):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=search
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
import builders.common
bind(harness, harness_file)
bind(package, package_dir + "/__init__.py", [package_dir])
from importlib import import_module
sys.exit(import_module(package + ".ab").export_main(sys.argv[6:]))
"""


# ---------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------


def _macs(shape) -> int:
    p = shape.problem()
    return p.N * p.Ho * p.Wo * p.K * p.Y * p.X * p.cpg


def _with(shape, dim: str, value: int):
    if dim == "cpg":
        return replace(shape, C=value * shape.G)
    if dim == "kpg":
        return replace(shape, K=value * shape.G)
    if dim == "G":
        return replace(shape, G=value, C=shape.cpg * value, K=shape.kpg * value)
    return replace(shape, **{dim: value})


def default_shape(instance, harness) -> Any:
    """The shape an instance is timed on when the caller names none.

    Starts from the last of ``smallest_shapes`` (the smallest admitted shape
    that spans two workgroups on every grid axis its probe problem spans
    several on, with the probe's filter geometry). Then, doubling one extent
    at a time and keeping a step only when the dispatcher still admits the
    instance:

    1. the channels per group, until the reduction extent (taps times
       channels per group) reaches :data:`MAIN_LOOP_REDUCTION`: the main
       loop of a workgroup gets long before anything else grows;
    2. the outputs per group, image rows, image columns, batch and groups in
       turn, until the problem holds :data:`TARGET_MACS` multiply-accumulates.

    A family whose channel counts are fixed by its binary (depthwise, the
    small-channel direct kernels) skips the steps its admission refuses.
    Deterministic, so both trees of a comparison get the same shape.
    """
    shape = harness.smallest_shapes(instance)[-1]

    def grow(dim: str) -> bool:
        nonlocal shape
        current = getattr(shape, dim)
        if 2 * current > _GROW_CAPS[dim]:
            return False
        trial = _with(shape, dim, 2 * current)
        if not harness.admits(instance, trial)[0]:
            return False
        shape = trial
        return True

    while shape.Y * shape.X * shape.cpg < MAIN_LOOP_REDUCTION and grow("cpg"):
        pass
    moved = True
    while moved and _macs(shape) < TARGET_MACS:
        moved = False
        for dim in ("kpg", "Hi", "Wi", "N", "G"):
            if _macs(shape) >= TARGET_MACS:
                break
            moved = grow(dim) or moved
    return shape


def shape_from_text(text: str, instance, harness) -> Any:
    """``N,C,H,W,K`` on the instance's filter geometry and group count (those
    of its smallest shape): the caller's choice of problem size."""
    try:
        n, c, h, w, k = (int(v) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"--shape wants N,C,H,W,K, got {text!r}") from None
    base = harness.smallest_shapes(instance)[-1]
    shape = replace(base, N=n, C=c, K=k, Hi=h, Wi=w)
    ok, why = harness.admits(instance, shape)
    if not ok:
        raise SystemExit(f"{instance.id} does not accept {shape.short()}: {why}")
    return shape


# ---------------------------------------------------------------------
# Export (runs in the tree being exported)
# ---------------------------------------------------------------------


def _operand_shapes(shape) -> dict[str, tuple[int, ...]]:
    p = shape.problem()
    x = (p.N, p.Hi, p.Wi, p.C)
    y = (p.N, p.Ho, p.Wo, p.K)
    w = (p.K, p.Y, p.X, p.cpg)
    return {"x": x, "dx": x, "y": y, "dy": y, "w": w, "dw": w, "dw16": w}


_INPUTS = {"fwd": ("x", "w"), "dgrad": ("dy", "w"), "wgrad": ("dy", "x")}


def _spell(value: Any, bases: Mapping[str, int]) -> Any:
    """A kernarg value as JSON: an integer, or the buffer a pointer names."""
    if isinstance(value, float):
        return {"f": value}
    value = int(value)
    for name, base in bases.items():
        if base <= value < base + _SENTINEL_SPAN:
            return {"ptr": name, "offset": value - base}
    return value


def export_main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the export subprocess: build and compile one instance
    for one shape in the imported tree and write its launch plan."""
    import importlib

    harness = importlib.import_module(_HARNESS)
    parser = argparse.ArgumentParser(prog="conv_blocks ab export")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--shape", help="a ConvShape as JSON, or N,C,H,W,K")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        instance = harness.instance_by_id(args.instance)
    except KeyError:
        print(f"this tree has no catalog instance {args.instance}", file=sys.stderr)
        return 2
    if args.shape is None:
        shape = default_shape(instance, harness)
    elif args.shape.lstrip().startswith("{"):
        shape = harness.ConvShape(**json.loads(args.shape))
    else:
        shape = shape_from_text(args.shape, instance, harness)
    ok, why = harness.admits(instance, shape)
    if not ok:
        print(f"{instance.id} does not accept {shape.short()}: {why}", file=sys.stderr)
        return 2

    built = harness.build(instance, shape)
    compiled = harness.compile(built)
    plan = built.plan
    out_name = harness.output_buffer(built)
    # Plan fields newer than some base trees default to "none".
    out_dtype = getattr(plan, "buffer_dtypes", {}).get(out_name, instance.dtype)
    zeroed = set(getattr(plan, "zero_outputs", ())) | set(
        getattr(plan, "zero_workspaces", ())
    )
    shapes = _operand_shapes(shape)
    # The harness is this checkout's (bound by path), so it sizes every tree's
    # plan the way its own run() allocates it.
    sizes = harness.buffer_sizes(built)
    bases = {
        name: _SENTINEL_BASE + (i + 1) * _SENTINEL_SPAN
        for i, name in enumerate(sorted(sizes))
    }

    args.out.mkdir(parents=True, exist_ok=True)
    steps = []
    for i, step in enumerate(plan.steps):
        comgr_input = built.kernels[step.identity]
        (args.out / f"step{i}.hsaco").write_bytes(compiled.code_objects[step.identity])
        (args.out / f"step{i}.ll").write_text(comgr_input.llvm_text)
        values = plan.values(step, bases, sizes)
        steps.append(
            {
                "kernel_name": comgr_input.kernel_name,
                "hsaco": f"step{i}.hsaco",
                "llvm": f"step{i}.ll",
                "ir_sha256": hashlib.sha256(comgr_input.llvm_text.encode()).hexdigest(),
                "signature": list(step.signature),
                "grid": list(step.grid),
                "block": list(step.block),
                "values": {k: _spell(v, bases) for k, v in values.items()},
                "is_instance": step.identity == instance.identity,
            }
        )
    import kernels

    root = rocke_root_of(Path(kernels.__file__).resolve().parent)
    manifest = {
        "instance": instance.id,
        "label": instance.label,
        "arch": instance.arch,
        "direction": instance.direction,
        "dtype": instance.dtype,
        "shape": asdict(shape),
        "shape_short": shape.short(),
        "macs": _macs(shape),
        "tree": tree_identity(root),
        "rocke_root": str(root),
        "inputs": list(_INPUTS[instance.direction]),
        "output": {
            "name": out_name,
            "dtype": out_dtype,
            "shape": list(shapes[out_name]),
        },
        "buffers": sizes,
        "zeroed": sorted(zeroed),
        # The partial sums the output takes depend on it (the error bound).
        "split_k": int(getattr(plan, "split_k", 1) or 1),
        "sub_gemm_table": list(plan.sub_gemm_table) if plan.num_sub_gemms else None,
        "steps": steps,
    }
    (args.out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


def export_instance(
    rocke_root: Path, instance_id: str, shape_arg: str | None, out_dir: Path
) -> dict[str, Any]:
    """Export ``instance_id`` from the tree at ``rocke_root`` (see the module
    docstring) and return its manifest."""
    harness_file = rocke_root_of() / "library" / "builders" / "common"
    cmd = [
        sys.executable,
        "-c",
        _BOOTSTRAP,
        str(rocke_root),
        str(_PACKAGE_DIR),
        _PACKAGE,
        str(harness_file / "conv_instances.py"),
        _HARNESS,
        "--instance",
        instance_id,
        "--out",
        str(out_dir),
    ]
    if shape_arg is not None:
        cmd += ["--shape", shape_arg]
    # No bytecode is written into the exported tree.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(
            f"export of {instance_id} from {rocke_root} failed "
            f"(exit {proc.returncode}):\n{proc.stderr[-3000:]}"
        )
    return json.loads((out_dir / MANIFEST).read_text())


# ---------------------------------------------------------------------
# Time (this process)
# ---------------------------------------------------------------------


def _u8(a):
    return (ctypes.c_uint8 * a.nbytes).from_buffer(a)


class _Arm:
    """One arm on the device: its launchers, its output and scratch."""

    def __init__(self, label: str, manifest: Mapping[str, Any], root: Path, rt) -> None:
        from rocke.runtime.launcher import KernelLauncher

        self.label = label
        self.manifest = manifest
        self._rt = rt
        self.ptrs: dict[str, int] = {}
        self.launchers = [
            KernelLauncher(
                hsaco=(root / step["hsaco"]).read_bytes(),
                kernel_name=step["kernel_name"],
                signature=step["signature"],
            )
            for step in manifest["steps"]
        ]

    def bind(self, inputs: Mapping[str, int]) -> None:
        """Allocate this arm's own buffers beside the shared ``inputs``."""
        import numpy as np

        self.ptrs = dict(inputs)
        for name, nbytes in self.manifest["buffers"].items():
            if name not in self.ptrs:
                self.ptrs[name] = self._rt.alloc(nbytes)
        table = self.manifest["sub_gemm_table"]
        if table is not None:
            host = np.array(table, dtype=np.int32)
            self._rt.memcpy_h2d(self.ptrs["sub_gemms"], _u8(host), host.nbytes)

    def _values(self, step: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for name, value in step["values"].items():
            if isinstance(value, dict) and "ptr" in value:
                out[name] = self.ptrs[value["ptr"]] + value["offset"]
            elif isinstance(value, dict):
                out[name] = value["f"]
            else:
                out[name] = value
        return out

    def launch_fn(self) -> Callable[[], None]:
        """One run of the whole launch plan, steps in order."""
        from rocke.runtime.launcher import LaunchConfig

        calls = [
            (
                launcher,
                self._values(step),
                LaunchConfig(
                    grid=tuple(step["grid"]), block=tuple(step["block"]), fence=True
                ),
            )
            for launcher, step in zip(self.launchers, self.manifest["steps"])
        ]

        def fn() -> None:
            for launcher, values, config in calls:
                launcher(values, config=config)

        return fn

    def reset(self, poison: int) -> None:
        """Scratch and output as a first launch finds them: zero where the
        plan accumulates, ``poison`` elsewhere."""
        m = self.manifest
        for name, nbytes in m["buffers"].items():
            if name in m["inputs"] or name == "sub_gemms":
                continue
            self._rt.memset(
                self.ptrs[name], 0 if name in m["zeroed"] else poison, nbytes
            )

    def free(self, shared: Sequence[str]) -> None:
        self._rt.sync()
        for launcher in self.launchers:
            launcher.unload()
        for name, ptr in self.ptrs.items():
            if name not in shared:
                self._rt.free(ptr)
        self.ptrs = {}


def arm_bound(manifest: Mapping[str, Any], harness, shape, inputs, reference):
    """The per-element error bound of an arm's output on ``inputs``:
    ``harness.error_bound`` of the arm's own launch plan as its export
    recorded it (output buffer and dtype, what the plan zeroes, its split-K
    degree: how many partial sums a 16-bit output takes). None where the
    harness has no per-element bound (fp32 and tf32 inputs)."""
    out = manifest["output"]
    plan = SimpleNamespace(
        steps=[SimpleNamespace(buffers=(None, None, out["name"]))],
        buffer_dtypes={out["name"]: out["dtype"]},
        zero_outputs=tuple(manifest["zeroed"]),
        split_k=int(manifest.get("split_k", 1)),
    )
    instance = SimpleNamespace(direction=manifest["direction"], dtype=manifest["dtype"])
    built = SimpleNamespace(instance=instance, shape=shape, plan=plan)
    return harness.error_bound(built, inputs, reference)


def _gate(
    arm: _Arm, harness, reference, bound, keep: dict | None = None
) -> dict[str, Any]:
    """Run ``arm`` once from fresh buffers and judge its output against
    ``reference``: every element within ``bound`` (:func:`arm_bound`), or
    peak-relative within :data:`TOLERANCE` when ``bound`` is None. The
    decoded output goes to ``keep[arm.label]`` when ``keep`` is given."""
    import numpy as np
    from rocke.numeric import storage

    out = arm.manifest["output"]
    arm.reset(harness.POISON)
    arm.launch_fn()()
    arm._rt.sync()
    host = np.empty(out["shape"], dtype=storage.host_dtype(out["dtype"]))
    arm._rt.memcpy_d2h(_u8(host), arm.ptrs[out["name"]], host.nbytes)
    values = storage.decode(host, out["dtype"])
    if bound is None:
        verdict = harness.compare(values, reference, tol=TOLERANCE)
        judged, limit = "peak-relative", TOLERANCE
    else:
        verdict = harness.compare_to_bound(values, reference, bound)
        judged, limit = "per-element bound", 1.0
    if keep is not None:
        keep[arm.label] = values
    return {
        "pass": bool(verdict.passed),
        "error": float(verdict.error),
        "judged": judged,
        "why": verdict.why,
        "limit": limit,
        "dtype": arm.manifest["dtype"],
        "output_sha256": hashlib.sha256(host.tobytes()).hexdigest(),
    }


def mutual_difference(head, base) -> dict[str, float]:
    """How far the head's output is from the base's, element by element:
    the largest difference over the base's largest magnitude, and the mean
    difference over the base's mean magnitude. Zero for identical outputs."""
    import numpy as np

    head = np.asarray(head, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    diff = np.abs(head - base)
    peak, mean = float(np.abs(base).max()), float(np.abs(base).mean())
    return {
        "max_relative": float(diff.max()) / peak if peak else float(diff.max()),
        "mean_relative": float(diff.mean()) / mean if mean else float(diff.mean()),
    }


def bitwise_gate(
    check_pre: Mapping[str, Any], check_post: Mapping[str, Any], same_code: bool
) -> tuple[bool, str]:
    """The exact half of the numeric gate: ``(passed, what it found)``.

    With the same IR in both trees, the head runs the base's kernels, so its
    output must be the base's bit for bit, before and after the timing; so
    must the control's. That holds only where the base itself is
    deterministic: when its four outputs (base and control, before and
    after) differ among themselves, the exact comparison cannot apply and
    the reference check alone gates."""

    def sha(stage, label):
        return stage[label]["output_sha256"]

    base = {
        sha(stage, label)
        for stage in (check_pre, check_post)
        for label in (
            "base",
            "control",
        )
    }
    if len(base) > 1:
        return True, "base output not deterministic; no bitwise comparison"
    if not same_code:
        return True, "IR differs; outputs compared to the reference only"
    head = {sha(check_pre, "head"), sha(check_post, "head")}
    if head != base:
        return False, "same IR but the head's output differs from the base's"
    return True, "same IR, outputs bit-identical"


def _time_arms(arms: Sequence[_Arm], rounds: int, sample_ms: float) -> list[dict]:
    from rocke.runtime import time_launches

    from benchmarks.common.attention_dense_strided_ab import (
        order_schedule,
        round_up_rounds,
    )

    from .harness import settled_sample

    fns = {arm.label: arm.launch_fn() for arm in arms}
    iters = {}
    time_launches(fns[arms[0].label], warmup=0, iters=20)
    for label, fn in fns.items():
        us = time_launches(fn, warmup=3, iters=5) * 1e3
        iters[label] = max(2, min(2000, int(sample_ms * 1e3 / max(us, 1.0))))
    out = []
    labels = [arm.label for arm in arms]
    for r, order in enumerate(
        order_schedule(labels, round_up_rounds(rounds, len(labels)))
    ):
        for pos, label in enumerate(order):
            us = settled_sample(fns[label], iters[label])
            out.append({"round": r, "pos": pos, "arm": label, "us": us})
    return out


def _same_plan(base: Mapping[str, Any], head: Mapping[str, Any]) -> str:
    """Why the two exports are not one comparison, or ``""``."""
    for key in ("instance", "label", "arch", "shape", "inputs"):
        if base[key] != head[key]:
            return f"{key} differs: base {base[key]!r}, head {head[key]!r}"
    if base["output"] != head["output"]:
        return f"output differs: base {base['output']}, head {head['output']}"
    return ""


def run_ab(args: argparse.Namespace) -> int:
    """The ``ab`` command. Exit code 0 for ``faster`` or ``within noise``,
    1 for ``slower`` or a failed numeric gate, 3 for ``too noisy``, 2 for
    refused input."""
    import importlib

    import numpy as np
    from rocke.runtime import Runtime
    from rocke.runtime.hip_module import get_device_arch

    harness = importlib.import_module(_HARNESS)
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.ExitStack() as trees:
        base_root = trees.enter_context(base_worktree(args.base))
        base = export_instance(base_root, args.instance, args.shape, out_dir / "base")
        head_root = (
            trees.enter_context(base_worktree(args.head))
            if args.head
            else rocke_root_of()
        )
        # The head is built for the shape the base export settled on.
        head = export_instance(
            head_root, args.instance, json.dumps(base["shape"]), out_dir / "head"
        )
    base["ref"], head["ref"] = args.base, args.head or "(this tree)"
    mismatch = _same_plan(base, head)
    if mismatch:
        print(f"not one comparison: {mismatch}", file=sys.stderr)
        return 2
    device_arch = get_device_arch()
    if device_arch != base["arch"]:
        print(
            f"{args.instance} needs a {base['arch']} device; this one is {device_arch}",
            file=sys.stderr,
        )
        return 2

    shape = harness.ConvShape(**base["shape"])
    carrier = SimpleNamespace(direction=base["direction"], dtype=base["dtype"])
    inputs = harness.make_inputs(carrier, shape, args.seed)
    reference = harness.reference(carrier, shape, inputs)
    # Each tree's own plan sets its bound; the control runs the base's.
    bounds = {
        label: arm_bound(manifest, harness, shape, inputs, reference)
        for label, manifest in (("base", base), ("head", head))
    }
    bounds["control"] = bounds["base"]

    rt = Runtime()
    shared: dict[str, int] = {}
    for name, host in inputs.items():
        host = np.ascontiguousarray(host)
        shared[name] = rt.alloc(host.nbytes)
        rt.memcpy_h2d(shared[name], _u8(host), host.nbytes)
    arms = [
        _Arm("base", base, out_dir / "base", rt),
        _Arm("head", head, out_dir / "head", rt),
        _Arm("control", base, out_dir / "base", rt),
    ]
    result: dict[str, Any] = {
        "tool": "conv_blocks ab",
        "instance": base["instance"],
        "label": base["label"],
        "arch": base["arch"],
        "shape": base["shape"],
        "shape_short": base["shape_short"],
        "macs": base["macs"],
        "arms": {
            arm.label: {
                "ref": arm.manifest["ref"],
                "tree": arm.manifest["tree"],
                "kernels": [
                    {"name": s["kernel_name"], "ir_sha256": s["ir_sha256"]}
                    for s in arm.manifest["steps"]
                ],
            }
            for arm in arms
        },
        "timing": {
            "method": "block: rocke.runtime.time_launches over the launch plan",
            "rounds": args.rounds,
            "sample_ms": args.sample_ms,
        },
    }
    same_code = [s["ir_sha256"] for s in base["steps"]] == [
        s["ir_sha256"] for s in head["steps"]
    ]
    result["same_code"] = same_code
    try:
        for arm in arms:
            arm.bind(shared)
        outputs: dict[str, Any] = {}
        result["check_pre"] = {
            a.label: _gate(a, harness, reference, bounds[a.label], outputs)
            for a in arms
        }
        result["head_vs_base"] = mutual_difference(outputs["head"], outputs["base"])
        del outputs
        if all(c["pass"] for c in result["check_pre"].values()):
            result["measurements"] = _time_arms(arms, args.rounds, args.sample_ms)
            result["check_post"] = {
                a.label: _gate(a, harness, reference, bounds[a.label]) for a in arms
            }
    finally:
        for arm in arms:
            arm.free(list(shared))
        for ptr in shared.values():
            rt.free(ptr)

    gates_ok = "check_post" in result and all(
        c["pass"]
        for stage in ("check_pre", "check_post")
        for c in result[stage].values()
    )
    if "check_post" in result:
        exact, found = bitwise_gate(
            result["check_pre"], result["check_post"], same_code
        )
        result["bitwise"] = {"pass": exact, "found": found}
        gates_ok = gates_ok and exact
    print(f"instance  {base['instance']}  ({base['label']})")
    print(f"shape     {base['shape_short']}")
    print(
        f"base      {args.base} ({base['tree']['head']})\n"
        f"head      {head['ref']} ({head['tree']['head']})"
        + ("  [same IR as base]" if same_code else "")
    )
    for stage in ("check_pre", "check_post"):
        for label, c in result.get(stage, {}).items():
            state = "pass" if c["pass"] else f"FAIL: {c['why']}"
            print(
                f"{stage:11s}{label:8s} {c['judged']} error "
                f"{c['error']:.3g} (limit {c['limit']:g}) {state}"
            )
    diff = result["head_vs_base"]
    print(
        f"head vs base  max relative difference {diff['max_relative']:.3g}, "
        f"mean {diff['mean_relative']:.3g}"
        + (f"  ({result['bitwise']['found']})" if "bitwise" in result else "")
    )
    if not gates_ok:
        result["verdict"] = "check failed"
        (out_dir / RESULT).write_text(json.dumps(result, indent=1) + "\n")
        why = (result.get("bitwise") or {}).get("found", "")
        if (result.get("bitwise") or {}).get("pass", True):
            why = "an arm failed its reference check"
        print(f"verdict   none: {why}", file=sys.stderr)
        return 1

    change = stats.ratio_summary(result["measurements"], "head", "base", seed=args.seed)
    control = stats.ratio_summary(
        result["measurements"], "control", "base", seed=args.seed
    )
    verdict, band = stats.ab_verdict(change, control)
    result.update(
        head_over_base=change,
        control_over_base=control,
        noise_band=band,
        verdict=verdict,
    )
    (out_dir / RESULT).write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"head/base time  {change['median']:.4f} [{change['lo']:.4f}, "
        f"{change['hi']:.4f}]  spread {100 * change['spread']:.2f}%  "
        f"({change['rounds']} rounds)"
    )
    print(
        f"control/base    {control['median']:.4f} [{control['lo']:.4f}, "
        f"{control['hi']:.4f}]  noise band {100 * band:.2f}%"
    )
    print(f"verdict   {verdict}")
    return {"faster": 0, "within noise": 0, "slower": 1}.get(verdict, 3)
