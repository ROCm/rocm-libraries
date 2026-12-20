# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Launch ONE catalog conv instance on one shape: the thing a profiler wraps.

The measured layers of the conv kernel health tools (hardware counters, the
instruction trace) both run "a command line that launches one kernel N
times" under ``rocprofv3``. This is that command line. It is a thin loop over
the instance harness (:mod:`builders.common.conv_instances`): the harness
resolves the instance, builds its pinned dispatch and launch plan, compiles
it and holds the CPU reference; this file only picks a shape whose main loop
dominates and launches the plan ``warmup + iters`` times on one set of
buffers. It measures nothing itself.

``--verify`` runs the harness's own numeric check (poisoned output, float64
reference; every output element within its own error bound where the harness
has one, else the peak-relative :data:`VERIFY_TOL`) on the instance's
smallest accepted shape and launches nothing else: the measured layers run it before anything is
profiled, because a number from a kernel that computes the wrong thing means
nothing.

An instance is named by its harness id
(``<arch>/<direction>/<algorithm>/<dtype>/<hash>``) or by its lossless label.

Usage (from ``rocke/``, ``PYTHONPATH=platform/python:library``)::

    python -m benchmarks.common.conv_health.launch --instance ID --verify
    python -m benchmarks.common.conv_health.launch --instance ID --iters 20
    python -m benchmarks.common.conv_health.launch --instance ID --describe
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")

#: Peak-normalised relative error a verified run must stay under where the
#: harness has no per-element error bound (fp32 and tf32 inputs): the bound
#: of the conv ``--verify`` drivers and of the per-instance checks.
VERIFY_TOL = 5e-2

#: Output elements the measured shape aims for (many times the GPU's resident
#: tiles, so every workgroup slot runs several tiles and the main loop many
#: times, and the prologue and epilogue are a small share), and the cap on
#: how often the shape is doubled.
_TARGET_OUTPUT = 1 << 23
_MAX_DOUBLINGS = 16


def resolve(instance_id: str):
    """The harness :class:`ConvInstance` named by ``instance_id`` (id or label)."""
    from builders.common.conv_instances import instance_by_id

    return instance_by_id(instance_id)


def _work(instance, shape) -> int:
    """Output elements, or for wgrad the reduction length times the output:
    what has to grow for the main loop to dominate."""
    p = shape.problem()
    if instance.direction == "fwd":
        return p.N * p.Ho * p.Wo * p.K
    if instance.direction == "dgrad":
        return p.N * p.Hi * p.Wi * p.C
    return p.N * p.Ho * p.Wo * p.K


def measure_shape(instance):
    """A shape the instance admits that is large enough for its main loop to
    dominate: its smallest accepted shape, doubled one extent at a time
    (channels where the binary does not fix them, groups where it does, then
    batch and image) while the dispatcher still admits it. Admission keeps
    the binary's fixed geometry (filter, stride, channels per group)."""
    from builders.common.conv_instances import admits, smallest_shape

    shape = smallest_shape(instance)
    for _ in range(_MAX_DOUBLINGS):
        grown = set()
        for dim in ("C", "K", "G", "N", "Hi", "Wi"):
            if _work(instance, shape) >= _TARGET_OUTPUT:
                return shape
            if dim == "G" and grown & {"C", "K"}:
                # Per-group channels grew: groups only grow where the binary
                # fixes the channels per group (depthwise, grouped kernels).
                continue
            if dim == "G":
                fields = {"G": shape.G * 2, "C": shape.C * 2, "K": shape.K * 2}
            else:
                fields = {dim: getattr(shape, dim) * 2}
            candidate = dataclasses.replace(shape, **fields)
            if admits(instance, candidate)[0]:
                shape = candidate
                grown.add(dim)
        if not grown:
            break
    return shape


def parse_shape(instance, text: str):
    """``"N=8,C=64,..."`` over the instance's smallest shape -> ConvShape."""
    from builders.common.conv_instances import smallest_shape

    fields = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        key, _, value = item.partition("=")
        if not value:
            raise ValueError(f"shape item {item!r} is not KEY=VALUE")
        fields[key.strip()] = int(value)
    return dataclasses.replace(smallest_shape(instance), **fields)


def describe(compiled) -> dict:
    """What a capture needs to know about the compiled instance."""
    built = compiled.built
    inst = built.instance
    return {
        "instance": inst.id,
        "label": inst.label,
        "algorithm": inst.algorithm,
        "direction": inst.direction,
        "dtype": inst.dtype,
        "llvm_flavor": inst.identity.llvm_flavor,
        "shape": dataclasses.asdict(built.shape),
        "kernel_symbol": built.kernel_name,
        "kernels": [built.kernels[s.identity].kernel_name for s in built.plan.steps],
        "steps": [
            {"grid": list(s.grid), "block": list(s.block)} for s in built.plan.steps
        ],
    }


def launch(compiled, inputs, *, iters: int, warmup: int) -> None:
    """Launch every step of the plan ``warmup + iters`` times on one set of
    buffers, binding the kernel arguments once (a loop that re-packs them per
    launch would time the host, not a short kernel). Buffers are laid out as
    :func:`builders.common.conv_instances.run` lays them out."""
    import numpy as np
    from rocke.numeric import storage
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from builders.common.conv_instances import output_buffer

    built = compiled.built
    plan = built.plan
    p = built.shape.problem()
    out_name = output_buffer(built)
    out_dtype = plan.buffer_dtypes.get(out_name, built.instance.dtype)
    out_shape = {
        "y": (p.N, p.Ho, p.Wo, p.K),
        "dx": (p.N, p.Hi, p.Wi, p.C),
    }.get(out_name, (p.K, p.Y, p.X, p.cpg))
    sizes = {name: a.nbytes for name, a in inputs.items()}
    sizes[out_name] = int(np.prod(out_shape)) * storage.host_dtype(out_dtype).itemsize
    sizes.update(plan.workspaces)
    table = None
    if plan.num_sub_gemms:
        table = np.array(plan.sub_gemm_table, dtype=np.int32)
        sizes["sub_gemms"] = table.nbytes
    zero = tuple(plan.zero_workspaces) + tuple(plan.zero_outputs)
    rt = Runtime()
    ptrs = {name: rt.alloc(nbytes) for name, nbytes in sizes.items()}
    launchers: list = []
    try:
        for name, a in inputs.items():
            rt.memcpy_h2d(ptrs[name], as_u8_buffer(a), a.nbytes)
        if table is not None:
            rt.memcpy_h2d(ptrs["sub_gemms"], table.ctypes.data, table.nbytes)
        for step in plan.steps:
            launchers.append(
                KernelLauncher(
                    hsaco=compiled.code_objects[step.identity],
                    kernel_name=built.kernels[step.identity].kernel_name,
                    signature=list(step.signature),
                )
            )
        bound = [
            launcher.bind(
                plan.values(step, ptrs, sizes),
                config=LaunchConfig(grid=step.grid, block=step.block, stream=0),
            )
            for launcher, step in zip(launchers, plan.steps)
        ]
        for _ in range(warmup + iters):
            for name in zero:
                rt.memset_async(ptrs[name], 0, sizes[name], 0)
            for run_step in bound:
                run_step()
        synchronize_and_release(0)
    finally:
        synchronize_and_release(0)
        for launcher in launchers:
            launcher.unload()
        for ptr in ptrs.values():
            rt.free(ptr)


# --------------------------------------------------------------------------- driving it


def library_root(tree: Path | None = None) -> Path:
    """The ``library`` directory of ``tree`` (a ``rocke`` directory), or of
    the checkout this file is in."""
    if tree is not None:
        return Path(tree) / "library"
    return Path(__file__).resolve().parents[3]


def sdk_bin_dir() -> Path | None:
    """The ``bin`` directory of the ROCm Python SDK this interpreter uses
    (TheRock's ``_rocm_sdk_core``), when it ships ``rocprofv3``.

    A profiler has to match the HIP runtime and COMGR the launcher loads: in
    an SDK environment the system ``rocprofv3`` puts its own ROCm libraries
    in front of the SDK's, and the launcher can no longer load COMGR.
    """
    import importlib.util

    try:
        spec = importlib.util.find_spec("_rocm_sdk_core")
    except (ImportError, ValueError):
        return None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        bin_dir = Path(loc) / "bin"
        if (bin_dir / "rocprofv3").is_file():
            return bin_dir
    return None


def launcher_env(tree: Path | None = None, **extra: str) -> dict[str, str]:
    """The environment a launcher of ``tree`` runs in: its ``platform/python``
    and ``library`` first on ``PYTHONPATH``, and the SDK's ``rocprofv3``
    (:func:`sdk_bin_dir`) first on ``PATH`` when there is one."""
    lib = library_root(tree)
    paths = [str(lib.parent / "platform" / "python"), str(lib)]
    env = dict(os.environ)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    sdk_bin = sdk_bin_dir()
    if sdk_bin is not None:
        env["PATH"] = os.pathsep.join([str(sdk_bin), env.get("PATH", "")])
    env.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")
    env.update(extra)
    return env


def profiler() -> str | None:
    """The ``rocprofv3`` a measurement runs: the SDK's, else ``PATH``'s."""
    sdk_bin = sdk_bin_dir()
    if sdk_bin is not None:
        return str(sdk_bin / "rocprofv3")
    return shutil.which("rocprofv3")


def launch_command(
    instance_id: str,
    *,
    iters: int = 10,
    warmup: int = 2,
    shape: str | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """The command line that launches ``instance_id``'s plan ``warmup + iters`` times."""
    cmd = [sys.executable, "-m", "benchmarks.common.conv_health.launch"]
    cmd += ["--instance", instance_id, "--iters", str(iters), "--warmup", str(warmup)]
    if shape:
        cmd += ["--shape", shape]
    return cmd + list(extra)


def _tagged(stdout: str, tag: str) -> dict | None:
    for line in stdout.splitlines():
        if line.startswith(tag + ": "):
            return json.loads(line[len(tag) + 2 :])
    return None


def verify(
    instance_id: str, *, tree: Path | None = None, shape: str | None = None
) -> dict:
    """Run the numeric check in a process of its own (never under a profiler).
    Returns its ``ConvHealthVerify`` record; ``passed`` is False on any failure."""
    cmd = launch_command(instance_id, extra=["--verify"])
    if shape:
        cmd += ["--shape", shape]
    proc = subprocess.run(
        cmd,
        check=False,
        env=launcher_env(tree),
        cwd=library_root(tree),
        capture_output=True,
        text=True,
    )
    got = _tagged(proc.stdout, "ConvHealthVerify")
    if got is None:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return {"instance": instance_id, "passed": False, "why": " | ".join(tail)}
    return got


def describe_instance(
    instance_id: str, *, tree: Path | None = None, shape: str | None = None
) -> dict:
    """Build and compile in a process of its own; :func:`describe`'s record."""
    cmd = launch_command(instance_id, shape=shape, extra=["--describe"])
    proc = subprocess.run(
        cmd,
        check=False,
        env=launcher_env(tree),
        cwd=library_root(tree),
        capture_output=True,
        text=True,
    )
    got = _tagged(proc.stdout, "ConvHealthLaunch")
    if got is None:
        raise RuntimeError(
            f"describing {instance_id} failed: {(proc.stderr or proc.stdout).strip()[-500:]}"
        )
    return got


def verify_here(inst, shape):
    """Run ``inst`` on ``shape`` in this process and judge its output: each
    element against its own error bound (:func:`error_bound`, the per-instance
    check's rule) where the harness has one, else peak-relative within
    :data:`VERIFY_TOL`. Returns the verdict and how it was judged."""
    from builders.common import conv_instances as ci

    inputs = ci.make_inputs(inst, shape)
    built = ci.build(inst, shape)
    got = ci.run(ci.compile(built), inputs)
    ref = ci.reference(inst, shape, inputs)
    bound = ci.error_bound(built, inputs, ref)
    if bound is None:
        return ci.compare(got, ref, tol=VERIFY_TOL), "peak-relative"
    return ci.compare_to_bound(got, ref, bound), "per-element bound"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instance", required=True, help="harness id or label")
    ap.add_argument(
        "--shape",
        default=None,
        help="KEY=VALUE,... over N,C,K,Hi,Wi,Y,X,G,stride_h,pad_h,... "
        "(the rest from the instance's smallest shape); default: a shape "
        "large enough for the main loop to dominate",
    )
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument(
        "--verify",
        action="store_true",
        help="check the output against the CPU reference on the smallest "
        "accepted shape (or --shape) and launch nothing else",
    )
    ap.add_argument(
        "--describe",
        action="store_true",
        help="build and compile, print a JSON description (kernel symbol, "
        "shape, grid) and exit without touching the GPU",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    from builders.common import conv_instances as ci

    args = _parser().parse_args(argv)
    try:
        inst = resolve(args.instance)
        if args.verify:
            shape = (
                parse_shape(inst, args.shape) if args.shape else ci.smallest_shape(inst)
            )
            verdict, judged = verify_here(inst, shape)
            line = {
                "instance": inst.id,
                "shape": shape.short(),
                "passed": verdict.passed,
                "error": verdict.error,
                "judged": judged,
                "why": verdict.why,
            }
            print("ConvHealthVerify: " + json.dumps(line), flush=True)
            return 0 if verdict.passed else 1
        shape = parse_shape(inst, args.shape) if args.shape else measure_shape(inst)
        compiled = ci.compile(ci.build(inst, shape))
    except (KeyError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.describe:
        print("ConvHealthLaunch: " + json.dumps(describe(compiled)), flush=True)
        return 0
    launch(compiled, ci.make_inputs(inst, shape), iters=args.iters, warmup=args.warmup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
