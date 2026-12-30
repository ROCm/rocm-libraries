# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Python-native rocKE manifest runner.

This replaces the C++ `example/ck_tile/dsl/common/launcher.cpp` path
for day-to-day rocKE development. The flow:

  1. `gen.py` emits a HSACO blob + `manifest.json`.
  2. Python loads the code object with `hipModuleLoadData`.
  3. Python allocates tensors (torch CUDA tensors), passes their raw pointers
     into `hipModuleLaunchKernel`, verifies with torch reference ops, and times
     with HIP events.

No host C++ compile is involved. The C++ launcher can stay as a CMake/CK-Tile
compatibility target, but this module is the maintained runtime path.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from .benchmark.perf import perfjson
from .runtime.hip_module import Runtime
from .instances.common.manifest_runner.gemm import (
    run_batched_gemm_manifest_problem,
    run_gemm_fp8_manifest_problem,
    run_gemm_iu8_manifest_problem,
    run_gemm_manifest_problem,
)
from .instances.common.manifest_runner.matmul_nbits import (
    run_matmul_nbits_manifest_problem,
)
from .instances.common.manifest_runner.simple_ops import run_simple_op_manifest_problem

# Try to import torch-based launcher, fall back to direct HIP timing if unavailable
try:
    from .runtime.launcher import time_launches

    HAS_TORCH_LAUNCHER = True
except ImportError:
    HAS_TORCH_LAUNCHER = False


@dataclass
class RunSummary:
    ms: float
    tflops: float
    gbps: float
    max_abs_diff: float = 0.0
    bad_count: int = 0
    total: int = 0


# The line ``--untimed`` prints after its launch completes: a correctness run's
# proof that the kernel ran, where a timed run prints ``Perf:``.
UNTIMED_LAUNCH_LINE = "launch: ok (untimed)"


@dataclass(frozen=True)
class CheckSummary:
    """What one untimed launch of a manifest's kernel showed.

    ``bad_count`` of the ``total`` compared output elements fall outside the
    reference tolerance; without ``verify`` nothing is compared, so
    ``bad_count`` is 0.
    """

    max_abs_diff: float
    bad_count: int
    total: int


# A problem builder turns (manifest, shape, verify) into the launch recipe
# ``(make_args, grid, block, flop, bytes_xfer, check)``, optionally followed by
# ``reset_outputs(rt, ptrs, stream)``: the reset of every output the kernel adds
# into (``None`` or absent when every launch overwrites its outputs). See
# :mod:`rocke.instances.common.manifest_runner.gemm` for the reference shape and
# ``rocke.dispatch.core.ProblemBinding`` for the same recipe as a dataclass.
ProblemBuilder = Callable[[dict, Optional[Tuple[int, int, int]], bool], tuple]

_RUNNERS: Dict[str, ProblemBuilder] = {}


def register_manifest_runner(kind: str, builder: ProblemBuilder) -> None:
    """Teach the runner how to execute one manifest ``kind``.

    A registry rather than a branch chain because the families that own the
    knowledge do not all live in this package: ``library/`` holds the attention
    and MoE builders, and it cannot add a case to a function in the shipped
    platform wheel. Registering from the owning module keeps the adapter beside
    the code that knows the buffer layout.
    """
    existing = _RUNNERS.get(kind)
    if existing is not None and existing is not builder:
        raise ValueError(
            f"manifest kind {kind!r} is already handled by "
            f"{existing.__module__}.{existing.__qualname__}"
        )
    _RUNNERS[kind] = builder


def registered_manifest_kinds() -> Tuple[str, ...]:
    """Every manifest kind this process can run, for error messages and CI.

    Includes library-owned kinds from ``_LIBRARY_RUNNER_MODULES`` even before
    their module has been lazily imported, so this stays accurate regardless
    of whether ``resolve_manifest_runner`` has already run for them.
    """
    return tuple(sorted(set(_RUNNERS) | set(_LIBRARY_RUNNER_MODULES)))


# Library-owned manifest runners: imported lazily on first use so the platform
# package stays importable without the library on sys.path. The module is
# imported via importlib (no top-level platform→library import) and the runner
# function is looked up by name. This extends the existing runner_module
# mechanism from manifest JSON to built-in library families.
_LIBRARY_RUNNER_MODULES: Dict[str, Tuple[str, str]] = {
    "deep_fused_conv_pool_fp16": (
        "kernels.common.deep_fused_conv_pool",
        "run_deep_fused_conv_pool_fp16_manifest_problem",
    ),
    "deep_fused_conv_pool_i8i4": (
        "kernels.gfx1151.deep_fused_conv_pool",
        "run_deep_fused_conv_pool_i8i4_manifest_problem",
    ),
    "conv_fp16": (
        "kernels.common.manifest_runner.conv",
        "run_conv_manifest_problem",
    ),
    "conv_bf16": (
        "kernels.common.manifest_runner.conv",
        "run_conv_manifest_problem",
    ),
    "conv_fp32": (
        "kernels.common.manifest_runner.conv",
        "run_conv_manifest_problem",
    ),
}


def resolve_manifest_runner(manifest: dict) -> ProblemBuilder:
    """Return the problem builder for ``manifest['kind']``.

    Built-in kinds are registered when this module is imported. A family
    whose pack/check lives outside this package (library builders, an
    out-of-tree adapter) sets ``manifest['runner_module']`` to an import
    path; that module is imported here so it can call
    :func:`register_manifest_runner`. The import is skipped when the kind
    is already registered, so a GEMM manifest is unaffected.

    Library-owned kinds (e.g. deep_fused_conv_pool_*) are resolved lazily
    via :data:`_LIBRARY_RUNNER_MODULES` — the library module is imported on
    first use so a standalone-installed rocke wheel stays importable without
    the library on sys.path.
    """
    kind = str(manifest["kind"])
    module_name = manifest.get("runner_module")
    if kind not in _RUNNERS and module_name:
        importlib.import_module(str(module_name))
    if kind not in _RUNNERS and kind in _LIBRARY_RUNNER_MODULES:
        mod_path, fn_name = _LIBRARY_RUNNER_MODULES[kind]
        mod = importlib.import_module(mod_path)
        register_manifest_runner(kind, getattr(mod, fn_name))
    try:
        return _RUNNERS[kind]
    except KeyError:
        raise ValueError(
            f"unsupported manifest kind {kind!r}; registered kinds are "
            f"{list(registered_manifest_kinds())}. A kind whose adapter lives "
            "outside this package must import that module first, or set "
            "manifest 'runner_module' to that import path."
        ) from None


def _register_builtin_runners() -> None:
    for kind in (
        "elementwise_fp16",
        "reduce_fp16",
        "layernorm_fp16",
        "rmsnorm_fp16",
        "transpose_fp16",
    ):
        register_manifest_runner(kind, run_simple_op_manifest_problem)
    register_manifest_runner("gemm_fp16", run_gemm_manifest_problem)
    register_manifest_runner("gemm_iu8", run_gemm_iu8_manifest_problem)
    register_manifest_runner("gemm_fp8", run_gemm_fp8_manifest_problem)
    register_manifest_runner("batched_gemm_fp16", run_batched_gemm_manifest_problem)
    register_manifest_runner("matmul_nbits_fp16", run_matmul_nbits_manifest_problem)
    # deep_fused_conv_pool_* and conv_{fp16,bf16,fp32} runners live in the
    # library tree and are resolved lazily via _LIBRARY_RUNNER_MODULES in
    # resolve_manifest_runner().


_register_builtin_runners()


def _parse_shape(s: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not s:
        return None
    parts = [int(x) for x in s.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"--shape expects three ints, got {s!r}")
    return parts[0], parts[1], parts[2]


def _load(manifest_path: Path, hsaco_path: Optional[Path]):
    manifest = json.loads(manifest_path.read_text())
    if hsaco_path is None:
        hsaco_path = manifest_path.parent / str(manifest["hsaco"])
    return manifest, hsaco_path.read_bytes(), hsaco_path


def _launch_timed(
    rt: Runtime,
    fn,
    grid,
    block,
    args: bytes,
    warmup: int,
    iters: int,
    cluster: Optional[Tuple[int, int, int]] = None,
) -> float:
    """Time `iters` repeats of `rt.launch(fn, grid, block, args)` on
    the default stream. `cluster` is the kernel's compiled cluster shape
    (the manifest's `cluster_dims`), passed to every launch.

    Delegates to `rocke.runtime.launcher.time_launches` when torch is
    available, so the manifest runner and the in-tree Launcher abstraction
    share one bench-timing path; see that function's docstring for the
    correctness rationale (no per-call module reload, no module unload,
    args buffer lifetime tracked by Runtime._pending_args).

    Falls back to direct HIP event timing when torch is unavailable
    (torch-free environments).
    """
    if HAS_TORCH_LAUNCHER:
        return time_launches(
            lambda: rt.launch(fn, grid, block, args, cluster=cluster),
            warmup=warmup,
            iters=iters,
        )
    else:
        # Fallback: Direct HIP event timing (torch-free)
        for _ in range(warmup):
            rt.launch(fn, grid, block, args, cluster=cluster)
        rt.sync()
        e0 = rt.event()
        e1 = rt.event()
        e0.record()
        for _ in range(iters):
            rt.launch(fn, grid, block, args, cluster=cluster)
        e1.record()
        e1.synchronize()
        total_ms = e0.elapsed_to(e1)
        e0.destroy()
        e1.destroy()
        return total_ms / iters


def _launch_untimed(
    rt: Runtime,
    fn: object,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: bytes,
    cluster: tuple[int, int, int] | None = None,
) -> None:
    """Launch once on the default stream and wait for the kernel; time nothing.

    `cluster` is the kernel's compiled cluster shape, as for `_launch_timed`.
    """
    rt.launch_blocking(fn, grid, block, args, cluster=cluster)


@dataclass(frozen=True)
class _PreparedLaunch:
    """A loaded kernel with its arguments in device memory, ready to launch.

    ``flop`` and ``bytes_xfer`` are the problem's work, which only the timed
    path turns into rates.
    """

    rt: Runtime
    fn: object  # the handle Runtime's module.get_function returns
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    args: bytes
    ptrs: tuple[int, ...]
    cluster: tuple[int, int, int] | None
    flop: float
    bytes_xfer: float
    check: Callable[[Runtime, tuple[int, ...]], tuple[float, int, int]]
    reset_outputs: Callable[[], None] | None
    """Queues the reset of every output the kernel adds into, on the default
    stream (the builder's ``reset_outputs`` on these pointers); ``None`` when
    every launch overwrites its outputs."""


@contextmanager
def _prepared_launch(
    manifest: dict[str, object],
    blob: bytes,
    shape: tuple[int, int, int] | None,
    verify: bool,
) -> Iterator[_PreparedLaunch]:
    """Load the manifest's kernel and place its arguments; free what was made.

    The problem builder runs before the device is touched: an unrunnable kind
    or a refused shape is a property of the manifest, and saying so should not
    need a GPU. Each device resource is released on exit, also when a later
    step of the setup raises.
    """
    builder = resolve_manifest_runner(manifest)
    recipe = builder(manifest, shape, verify)
    if len(recipe) not in (6, 7):
        raise ValueError(
            f"manifest runner failed - problem builder for kind "
            f"{manifest['kind']!r} returned {len(recipe)} elements, expected 6 "
            "(make_args, grid, block, flop, bytes_xfer, check) or 7 (with "
            "reset_outputs)"
        )
    make_args, grid, block, flop, bytes_xfer, check = recipe[:6]
    reset_outputs = recipe[6] if len(recipe) == 7 else None

    rt = Runtime()
    with ExitStack() as release:
        module = rt.load_module(blob)
        release.callback(module.unload)
        fn = module.get_function(str(manifest["kernel_name"]))
        args, ptrs = make_args(rt)
        for ptr in ptrs:
            release.callback(rt.free, ptr)
        ptrs = tuple(ptrs)
        cluster = manifest.get("cluster_dims")
        yield _PreparedLaunch(
            rt=rt,
            fn=fn,
            grid=grid,
            block=block,
            args=args,
            ptrs=ptrs,
            cluster=None if cluster is None else tuple(cluster),
            flop=flop,
            bytes_xfer=bytes_xfer,
            check=check,
            reset_outputs=(
                None
                if reset_outputs is None
                else functools.partial(reset_outputs, rt, ptrs, 0)
            ),
        )


def _checked_launch(launch: _PreparedLaunch) -> None:
    """One launch whose output ``check`` reads: reset what the kernel adds
    into, then launch and wait."""
    if launch.reset_outputs is not None:
        launch.reset_outputs()
    _launch_untimed(
        launch.rt, launch.fn, launch.grid, launch.block, launch.args, launch.cluster
    )


def run_manifest(
    manifest_path: Path,
    hsaco_path: Optional[Path] = None,
    *,
    shape: Optional[Tuple[int, int, int]] = None,
    verify: bool = False,
) -> RunSummary:
    manifest, blob, _resolved = _load(manifest_path, hsaco_path)
    warmup = int(manifest.get("warmup_iters", 5))
    iters = int(manifest.get("timed_iters", 100))
    with _prepared_launch(manifest, blob, shape, verify) as launch:
        ms = _launch_timed(
            launch.rt,
            launch.fn,
            launch.grid,
            launch.block,
            launch.args,
            warmup,
            iters,
            launch.cluster,
        )
        # The timed launches of a kernel that adds into its output piled up
        # their sums; check reads one more launch, made from reset outputs.
        if launch.reset_outputs is not None:
            _checked_launch(launch)
        max_abs_diff, bad_count, total = launch.check(launch.rt, launch.ptrs)
    return RunSummary(
        ms=ms,
        tflops=launch.flop / 1e9 / ms,
        gbps=launch.bytes_xfer / 1e6 / ms,
        max_abs_diff=max_abs_diff,
        bad_count=bad_count,
        total=total,
    )


def check_manifest(
    manifest_path: Path,
    hsaco_path: Path | None = None,
    *,
    shape: tuple[int, int, int] | None = None,
    verify: bool = False,
) -> CheckSummary:
    """Launch the manifest's kernel once, wait for it, and time nothing.

    The correctness counterpart of :func:`run_manifest`: one blocking launch,
    then, with ``verify``, the comparison with the reference. A fault or a
    failed GPU check raises from the launch.
    """
    manifest, blob, _resolved = _load(manifest_path, hsaco_path)
    with _prepared_launch(manifest, blob, shape, verify) as launch:
        _checked_launch(launch)
        max_abs_diff, bad_count, total = launch.check(launch.rt, launch.ptrs)
    return CheckSummary(max_abs_diff=max_abs_diff, bad_count=bad_count, total=total)


def _print_verify(summary: CheckSummary | RunSummary) -> None:
    print(
        f"verify max_abs_diff={summary.max_abs_diff:.8g} "
        f"bad={summary.bad_count}/{summary.total}"
    )


def _exit_code(summary: CheckSummary | RunSummary, verify: bool) -> int:
    """1 when a verified run found an element outside the tolerance, else 0."""
    return 1 if verify and summary.bad_count else 0


def _check_main(ns: argparse.Namespace) -> int:
    """``--untimed``: one launch, the verify line with ``--verify``, no ``Perf:``."""
    summary = check_manifest(
        Path(ns.manifest),
        Path(ns.hsaco),
        shape=_parse_shape(ns.shape),
        verify=ns.verify,
    )
    if ns.verify:
        _print_verify(summary)
    print(UNTIMED_LAUNCH_LINE)
    return _exit_code(summary, ns.verify)


def main(argv: Optional[list[str]] = None) -> int:
    # Pin the newest (torch-bundled) comgr/HIP runtime before loading any HSACO,
    # so runtime/flavor selection cannot depend on import order: a stale
    # /opt/rocm otherwise loads a disjoint HIP runtime (hipError 500 / wrong LLVM
    # flavor on a torch-newer-than-system venv). No-op when torch is absent.
    from .runtime.comgr import prefer_bundled_lib

    prefer_bundled_lib()
    ap = argparse.ArgumentParser()
    ap.add_argument("hsaco")
    ap.add_argument("manifest")
    ap.add_argument("--shape", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument(
        "--untimed",
        action="store_true",
        help="launch the kernel once and time nothing (correctness runs)",
    )
    ns = ap.parse_args(argv)
    if ns.untimed:
        return _check_main(ns)
    summary = run_manifest(
        Path(ns.manifest),
        Path(ns.hsaco),
        shape=_parse_shape(ns.shape),
        verify=ns.verify,
    )
    if ns.verify:
        _print_verify(summary)
    print(
        f"Perf: {summary.ms:.6g} ms, {summary.tflops:.6g} TFlops, {summary.gbps:.6g} GB/s"
    )
    # Machine-readable line for any tool measuring this command (the GEMM sweep
    # harness, rocke.benchmark.perf). Parse this rather than the human "Perf:"
    # string so that formatting changes above never silently drop metrics.
    perfjson.emit(
        ms=summary.ms,
        tflops=summary.tflops,
        gbps=summary.gbps,
        max_abs_diff=summary.max_abs_diff,
        bad_count=summary.bad_count,
        total=summary.total,
    )
    return _exit_code(summary, ns.verify)


if __name__ == "__main__":
    raise SystemExit(main())
