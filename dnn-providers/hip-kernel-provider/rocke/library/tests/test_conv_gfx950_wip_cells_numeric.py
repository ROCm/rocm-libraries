# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU numerics of the gfx950-only cells of the conv AOT grids.

The gfx950 work adds single cells and twins to existing families. The parity
emitters and goldens show that both engines emit the same IR for them; these
tests check the numbers the shipped binaries produce. Each binary is built as
``--compile-all`` builds it, into a private cache, and run on a problem it
accepts against the float64 reference:

* every :data:`~kernels.conv.direct_aot_jobs.GFX950_EXTRA_CELLS` cell, and the
  ``dense`` twins of the Toeplitz depthwise forward / dgrad
  (:data:`~kernels.conv.direct_aot_jobs.DW_WIN_DENSE_CPG`). A direct binary is
  run through the launch plan :func:`direct_plans` gives for its probe
  problem (:func:`probe_problem`), every step of it (weight transforms,
  folds, reductions), with the output pre-filled with NaN bytes so an
  element it never writes fails. A forward that reads a dgrad's own filter
  (flex ``wt``) runs as the forward of the stride-1 dgrad it serves;
* the patch dgrads of the implicit-GEMM grid the gfx950 work adds: the
  width-8 geometries (``CACHE_DGRAD_PATCH_GEOMETRIES_V8``) and the
  chiplet_swizzle twins (``CACHE_DGRAD_PATCH_CHIP_GEOMETRIES``), each
  launched on every patch-embedding problem below its identity admits, K
  tails included. fp16 and bf16 only: no fp32 patch spec is valid (its
  8-wide A load is 32 bytes), so the fp32 / TF32 grids build none. The
  split-K patch dgrads (``CACHE_DGRAD_PATCH_SPLIT_KS``) failed this check
  (wrong dX when K is not a multiple of tile_k * split_k) and are out of
  the grid.

A test collects every failing binary and reports them together. numpy is the
only hard dependency; no torch.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.host_cpus import available_cpus

GPU_ARCH = get_device_arch(0)
_ARCH = "gfx950"
_WAVE = 64
pytestmark = [
    pytest.mark.skipif(
        GPU_ARCH != _ARCH, reason=f"needs a gfx950 GPU (got {GPU_ARCH!r})"
    ),
    # The first test of each fixture compiles its binaries (about 900 in all).
    pytest.mark.rocke_measured_seconds(300),
]

_DENSE_VARIANTS = ("direct_depthwise_win", "direct_depthwise_dgrad_win")
_PATCH_DTYPES = ("fp16", "bf16")


# ---------------------------------------------------------------------------
# Direct cells
# ---------------------------------------------------------------------------


def _extra_cell_caps(cell):
    """``(direction, [caps])`` of the grid rows a GFX950_EXTRA_CELLS cell
    joins."""
    from kernels.conv import direct_aot_jobs as d

    v, _, kh, kw, ph, pw, st, cpg, kpg = cell[:9]
    dil = cell[10] if len(cell) > 10 else None
    direction, caps_list = d.DIRECT_CAPABILITIES[v]
    return direction, [
        c
        for c in caps_list
        if (c.KH, c.KW, c.PAD, c.PAD_W, c.stride, c.cpg, c.kpg)
        == (kh, kw, ph, pw, st, cpg, kpg)
        and (dil is None or (c.dil_h, c.dil_w) == dil)
    ]


def _caps_jobs_where(variant, direction, caps, dtype, keep):
    """The jobs of one grid cell (``_caps_jobs``) whose knobs pass ``keep``,
    with their helpers: the grid walk is narrowed, never changed."""
    from kernels.conv import direct_aot_jobs as d

    grid = d._knob_grid

    def narrowed(v, arch, dt, c=None):
        return (k for k in grid(v, arch, dt, c) if keep(k))

    d._knob_grid = narrowed
    try:
        return [
            job
            for _, job in d._caps_jobs(_ARCH, _WAVE, variant, direction, caps, dtype)[1]
        ]
    finally:
        d._knob_grid = grid


def direct_wip_jobs(which: str):
    """``[(case id, main BuildJob, [every BuildJob of its cell])]`` of the
    gfx950 direct cells ``which`` names (``extra`` or ``dense``)."""
    from kernels.conv import direct_aot_jobs as d

    out = []
    if which == "extra":
        for i, cell in enumerate(d.GFX950_EXTRA_CELLS):
            variant, dtype, knobs = cell[0], cell[1], cell[9]
            direction, caps_list = _extra_cell_caps(cell)
            for caps in caps_list:
                jobs = _caps_jobs_where(
                    variant, direction, caps, dtype, lambda k, kn=knobs: k == kn
                )
                for job in jobs:
                    if job.identity.algorithm == variant:
                        out.append((f"extra{i}:{job.identity.label()}", job, jobs))
        return out
    for variant in _DENSE_VARIANTS:
        direction, caps_list = d.DIRECT_CAPABILITIES[variant]
        for dtype in ("fp16", "bf16"):
            for caps in caps_list:
                if caps.cpg not in d.DW_WIN_DENSE_CPG:
                    continue
                jobs = _caps_jobs_where(
                    variant, direction, caps, dtype, lambda k: bool(k.get("dense"))
                )
                for job in jobs:
                    if job.identity.algorithm == variant:
                        out.append((f"dense:{job.identity.label()}", job, jobs))
    return out


def _fill_direct_cache(cache, jobs):
    from benchmarks.common import direct_kernel_sweep as dks
    from benchmarks.common.kernel_sweep import compile_jobs

    by_dtype = {}
    for job in jobs:
        by_dtype.setdefault(job.identity.dtype_a, {})[job.identity.stable_hash()] = job
    for dtype, unique in by_dtype.items():
        compile_jobs(
            cache=cache,
            all_jobs=list(unique.values()),
            build=dks.direct_kernel_for_job,
            arch=_ARCH,
            dtype=dtype,
            directions=sorted({j.identity.direction for j in unique.values()}),
            jobs=available_cpus(),
            log=lambda *_: None,
        )


def _direct_problem(job):
    """The probe problem of ``job``'s cell (the one its binary was built on)."""
    from kernels.conv import direct_aot_jobs as d

    variant = job.identity.algorithm
    caps = d.DirectCaps(**job.caps) if isinstance(job.caps, dict) else job.caps
    knobs = json.loads(job.identity.knobs) if job.identity.knobs else {}
    return d.probe_problem(caps, job.identity.dtype_a, variant, knobs)


def _run_direct_plan(plan, p, direction, dtype, *, poison):
    """Run every step of ``plan`` on ``p``; returns the peak relative error
    of its output against the float64 reference."""
    from benchmarks.common import direct_kernel_sweep as dks
    from kernels.common.conv_abi import conv_direct_output_dtype
    from kernels.conv.direct_aot_jobs import direct_storage_dtype
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from ._direct_conv_numeric import (
        direct_dgrad_reference,
        direct_fwd_reference,
        direct_wgrad_reference,
        stored_uniform,
    )

    sd = direct_storage_dtype(dtype)
    rng = np.random.default_rng(7)
    x_shape = (p.N, p.H, p.W, p.total_c)
    y_shape = (p.N, p.Ho, p.Wo, p.total_k)
    w_shape = (p.total_k, p.KH, p.KW, p.cpg)
    writes = {step.buffers[2] for step in plan.steps}
    if direction == "fwd":
        x, w = stored_uniform(rng, x_shape, sd), stored_uniform(rng, w_shape, sd)
        inputs = {"x": x, "w": w}
        out_name, out_shape, out_dtype = "y", y_shape, sd
        ref = direct_fwd_reference(p, storage.decode(x, sd), storage.decode(w, sd))
    elif direction == "dgrad":
        dy, w = stored_uniform(rng, y_shape, sd), stored_uniform(rng, w_shape, sd)
        inputs = {"dy": dy, "w": w}
        out_name, out_shape, out_dtype = "dx", x_shape, sd
        ref = direct_dgrad_reference(p, storage.decode(dy, sd), storage.decode(w, sd))
    else:
        dy, x = stored_uniform(rng, y_shape, sd), stored_uniform(rng, x_shape, sd)
        inputs = {"dy": dy, "x": x}
        out_name, out_shape = "dw", w_shape
        out_dtype = conv_direct_output_dtype(dtype, "wgrad")
        if "dw16" in writes:
            # the plan stores the 16-bit dW itself
            out_name, out_dtype = "dw16", sd
        ref = direct_wgrad_reference(p, storage.decode(x, sd), storage.decode(dy, sd))
    out_host = np.zeros(out_shape, dtype=storage.host_dtype(out_dtype))
    sizes = {name: a.nbytes for name, a in inputs.items()}
    sizes[out_name] = out_host.nbytes
    if out_name == "dw16":
        sizes["dw"] = 4 * out_host.size
    for name, nbytes in plan.workspaces.items():
        sizes[name] = max(sizes.get(name, 0), nbytes)
    rt = Runtime()
    ptrs = {name: rt.alloc(nbytes) for name, nbytes in sizes.items()}
    try:
        for name, a in inputs.items():
            rt.memcpy_h2d(ptrs[name], as_u8_buffer(a), a.nbytes)
        # wgrad accumulates dW; the forward and dgrad outputs start as NaN
        # bytes unless ``poison`` is off.
        fill = 0xFF if poison and direction != "wgrad" else 0
        rt.memset(ptrs[out_name], fill, sizes[out_name])
        if "dw" in ptrs and out_name != "dw":
            rt.memset(ptrs["dw"], 0, sizes["dw"])
        for name in plan.zeroed:
            rt.memset(ptrs[name], 0, sizes[name])
        for step in plan.steps:
            KernelLauncher(
                hsaco=step.hsaco_path.read_bytes(),
                kernel_name=step.kernel_name,
                signature=step.signature,
            )(
                dks.launch_values(step, ptrs, sizes),
                config=LaunchConfig(grid=step.grid, block=step.block, fence=True),
            )
        synchronize_and_release(0)
        rt.memcpy_d2h(as_u8_buffer(out_host), ptrs[out_name], out_host.nbytes)
    finally:
        for d in ptrs.values():
            rt.free(d)
    got = storage.decode(out_host, out_dtype)
    return peak_relative_error(got, ref, floor=1.0)


def check_direct_job(cache, job):
    """``None`` when ``job``'s binary matches the reference on its probe
    problem, else why not."""
    from benchmarks.common import direct_kernel_sweep as dks

    ident = job.identity
    direction = ident.direction.removeprefix("direct_")
    if not cache.has(ident):
        return "not built"
    p = _direct_problem(job)
    if dks._reads_krsc_dgrad_filter(ident):
        # A forward that reads a dgrad's own filter (flex ``wt``) only runs
        # as the forward of a stride-1 dgrad: check it as that dgrad, the
        # one whose transposed problem is the probe (the map is its own
        # inverse at stride 1).
        from kernels.common.conv_direct_grouped import dgrad_4c_transposed_problem

        p = dgrad_4c_transposed_problem(p)
        assert dgrad_4c_transposed_problem(p) == _direct_problem(job)
        direction = "dgrad"
    plans, rejected = dks.direct_plans(cache, p, direction, _ARCH)
    mine = [pl for pl in plans if pl.identity == ident]
    if not mine:
        why = [w for i, w in rejected if i == ident]
        return f"no plan on its probe problem ({why[:1] or 'not offered'})"
    tol = dks.direct_verify_tol(ident.dtype_a, _ARCH)
    plan = mine[0]
    err = _run_direct_plan(plan, p, direction, ident.dtype_a, poison=True)
    if not err < tol:
        return f"rel_err {err:.3g} >= {tol:g} on {p.short()}"
    return None


@pytest.fixture(scope="module")
def direct_cache():
    from benchmarks.common.kernel_cache import KernelCache

    with tempfile.TemporaryDirectory() as tmp:
        cache = KernelCache(Path(tmp), _ARCH)
        cases = direct_wip_jobs("extra") + direct_wip_jobs("dense")
        _fill_direct_cache(cache, [j for _, _, jobs in cases for j in jobs])
        yield cache, cases


def _check_direct(direct_cache, prefix):
    cache, cases = direct_cache
    mine = [(case, job) for case, job, _ in cases if case.startswith(prefix)]
    assert mine, f"no {prefix} cells in the grid"
    failures = [
        f"{case}: {why}"
        for case, job in mine
        if (why := check_direct_job(cache, job)) is not None
    ]
    print(f"{prefix}: {len(mine) - len(failures)}/{len(mine)} verified")
    assert not failures, f"{len(failures)}/{len(mine)} failed:\n" + "\n".join(failures)


def test_gfx950_extra_cells(direct_cache):
    _check_direct(direct_cache, "extra")


def test_dense_win_twins(direct_cache):
    _check_direct(direct_cache, "dense")


# ---------------------------------------------------------------------------
# Implicit-GEMM patch dgrads
# ---------------------------------------------------------------------------


def _patch_problems():
    """Patch-embedding dgrads (filter == stride, no padding); each binary
    runs on every one its identity admits. K = 160 and 192 leave a K tail
    at tile_k 64 and 128."""
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    rows = (
        (2, 64, 64, 3, 192, 16),
        (2, 28, 28, 64, 160, 2),
        (2, 28, 28, 64, 128, 2),
        (2, 32, 32, 4, 128, 4),
        (3, 30, 33, 2, 72, 3),
    )
    return [
        ConvProblem(N=n, Hi=h, Wi=w, C=c, K=k, Y=f, X=f, sH=f, sW=f)
        for n, h, w, c, k, f in rows
    ]


def patch_wip_jobs(dtype):
    """``[(kind, BuildJob)]``: the WIP patch dgrads of the gfx950 grid."""
    from kernels.conv import aot_jobs as aj
    from rocke.core.arch import ArchTarget

    out = []
    target = ArchTarget.from_gfx(_ARCH)
    for job in aj._dgrad_jobs(_ARCH, dtype, _WAVE, "mma", target, 1024):
        i = job.identity
        if not i.patch:
            continue
        geometry = (
            i.tile_m, i.tile_n, i.tile_k, i.warp_m, i.warp_n, i.warp_tile_n,
            i.pipeline,
        )  # fmt: skip
        if i.split_k > 1:
            out.append(("splitk", job))  # none ship (CACHE_DGRAD_PATCH_SPLIT_KS)
        elif i.chiplet_swizzle:
            out.append(("chiplet", job))
        elif (
            geometry in aj.CACHE_DGRAD_PATCH_GEOMETRIES_V8
            and geometry not in aj.CACHE_DGRAD_PATCH_GEOMETRIES
        ):
            out.append(("v8", job))
    return out


def check_patch_job(cache, job, dtype):
    """``None`` when ``job``'s binary matches the reference, else why not."""
    from benchmarks.common.benchmark_implicit_gemm_conv import verify_tol
    from kernels.conv import aot_jobs as aj
    from kernels.conv.kernel_identity import identity_supports_problem

    from .test_conv_dgrad_correctness import _dgrad_launch, _dgrad_reference

    ident = job.identity
    got_blob = cache.get(ident)
    if got_blob is None:
        return "not built"
    hsaco, meta = got_blob
    spec = aj.spec_for_job(job, dtype)
    sd = "fp32" if dtype == "tf32" else dtype
    admitted = [
        p
        for p in _patch_problems()
        if identity_supports_problem(ident, p, ident.llvm_flavor)[0]
    ]
    if not admitted:
        return "admits none of the patch problems"
    tol = verify_tol(dtype, _ARCH)
    for p in admitted:
        rng = np.random.default_rng(3)
        dy = storage.encode(rng.uniform(-1, 1, (p.N, p.Ho, p.Wo, p.K)), sd)
        w = storage.encode(rng.uniform(-1, 1, (p.K, p.Y, p.X, p.cpg)), sd)
        got = _dgrad_launch(
            spec,
            sd,
            dy,
            w,
            hsaco=hsaco,
            kernel_name=meta["kernel_name"],
            poison=True,
            problem=p,
        )
        dyv, wv = storage.decode(dy, sd), storage.decode(w, sd)
        if dtype == "tf32":
            from builders.common.conv_reference import tf32_reference_inputs

            dyv = tf32_reference_inputs(dyv, _ARCH)
            wv = tf32_reference_inputs(wv, _ARCH)
        from builders.common.conv_reference import conv_dgrad_reference

        ref = conv_dgrad_reference(dyv, wv, p)
        err = peak_relative_error(got, ref, floor=1.0)
        if not err < tol:
            return f"rel_err {err:.3g} >= {tol:g} on {p}"
    return None


@pytest.fixture(scope="module")
def patch_cache():
    from benchmarks.common.kernel_cache import KernelCache
    from benchmarks.common.kernel_sweep import compile_jobs
    from kernels.conv import aot_jobs as aj

    with tempfile.TemporaryDirectory() as tmp:
        cache = KernelCache(Path(tmp), _ARCH)
        cases = {}
        for dtype in _PATCH_DTYPES:
            cases[dtype] = patch_wip_jobs(dtype)
            compile_jobs(
                cache=cache,
                all_jobs=[j for _, j in cases[dtype]],
                build=aj.kernel_for_job,
                arch=_ARCH,
                dtype=dtype,
                directions=["dgrad"],
                jobs=available_cpus(),
                log=lambda *_: None,
            )
        yield cache, cases


@pytest.mark.parametrize("dtype", _PATCH_DTYPES)
@pytest.mark.parametrize("kind", ("v8", "chiplet"))
def test_patch_dgrad_twins(patch_cache, kind, dtype):
    cache, cases = patch_cache
    mine = [job for k, job in cases[dtype] if k == kind]
    assert mine, f"no {kind} patch dgrads in the {dtype} grid"
    failures = [
        f"{job.identity.label()}: {why}"
        for job in mine
        if (why := check_patch_job(cache, job, dtype)) is not None
    ]
    print(f"{kind}-{dtype}: {len(mine) - len(failures)}/{len(mine)} verified")
    assert not failures, f"{len(failures)}/{len(mine)} failed:\n" + "\n".join(failures)
