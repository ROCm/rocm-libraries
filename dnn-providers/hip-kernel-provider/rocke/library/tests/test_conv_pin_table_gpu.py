# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The shipped conv pin and route tables' kernels on a gfx942 device.

Every distinct kernel label the shipped tables name is rebuilt from the label
alone (:func:`kernels.conv.aot_jobs.rebuild_job_for_identity`), compiled into a
scratch AOT cache and launched the way a pinned route launches it
(:class:`benchmarks.common.conv_route_exec.RouteBinding`) on its table
problem with the depth cut down (the same form: padding, channels, height and
width; a tail split, whose full-tile count is the problem's own, on the table
problem), and compared with a float64 numpy reference. The x-halo y-ring dgrad kernels
are also launched repeatedly and must give bitwise-identical output.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from rocke.tests.gpu import probe_device_arch

from benchmarks.common.conv_route_check import _check, _operands, _ref
from dispatch import conv_pins as cp
from dispatch import conv_routes as cr


def _gfx942():
    arch, _ = probe_device_arch()
    return bool(arch) and arch.startswith("gfx942")


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gfx942(), reason="needs a gfx942 device"),
]

_ARCH = "gfx942"
# Output depth of the cut-down problem: enough for every depth tile and box
# split of the pinned kernels to see more than one slab.
_DEPTH = 6


def _shipped_cases() -> dict:
    """Pin label (with launch) -> the first table case that names it."""
    out: dict = {}
    tables = list(cp.shipped_conv_pin_tables().values())
    tables += list(cr.shipped_conv_route_tables().values())
    for path in tables:
        doc = json.loads(path.read_text())
        for mode, body in doc["modes"].items():
            for case, row in body["cases"].items():
                if row.get("kernel") and row.get("route", "direct") == "direct":
                    out.setdefault(
                        row["kernel"].strip(),
                        (f"{path.stem}#{mode}:{case}", row["cmd"]),
                    )
    return out


_CASES = _shipped_cases()


def _cut_depth(cmd: str) -> str:
    """``cmd`` with its input depth cut so the output depth is ``_DEPTH``."""
    pd = int(re.search(r"--pad_d (\d+)", cmd).group(1))
    return re.sub(r"--in_d \d+", f"--in_d {_DEPTH + 2 - 2 * pd}", cmd)


@pytest.fixture(scope="module")
def rt():
    from rocke.runtime.hip_module import Runtime

    return Runtime()


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    from benchmarks.common.kernel_cache import KernelCache

    return KernelCache(tmp_path_factory.mktemp("pinned_cache"), _ARCH)


def _compiled(cache, label: str):
    from benchmarks.common.kernel_sweep import compile_jobs
    from kernels.conv.aot_jobs import kernel_for_job, rebuild_job_for_identity
    from kernels.conv.kernel_identity import KernelIdentity

    ident = KernelIdentity.from_label(label.split()[0])
    if cache.get(ident) is None:
        job = rebuild_job_for_identity(ident)
        compile_jobs(
            cache=cache,
            all_jobs=[job],
            build=kernel_for_job,
            arch=_ARCH,
            dtype=ident.dtype_a,
            directions=[ident.direction],
            jobs=1,
            log=lambda *a, **k: None,
        )
    assert cache.get(ident) is not None, label


def _plan(label: str, cmd: str):
    routes = cr.routes_from_mapping(
        {"cases": {"pin": {"cmd": cmd, "route": "direct", "kernel": label}}},
        source="gpu-test",
    )
    req = cr.request_for_route(routes.by_case()["pin"], _ARCH)
    return cr.dispatch_conv_route(req, routes)


def _run(plan, cache, rt, A, Bt, D, repeats: int = 1, check=None):
    """Launch the plan ``repeats`` times into a poisoned ``D``; the first output
    (bf16 bits) is returned, every later one handed to ``check(first, out)``."""
    from benchmarks.common.conv_route_check import _poison
    from benchmarks.common.conv_route_exec import RouteBinding

    first = None
    rb = RouteBinding(
        plan,
        cache,
        rt,
        _ARCH,
        ptrs=(A.data_ptr(), Bt.data_ptr(), D.data_ptr()),
        sizes=(A.nbytes, Bt.nbytes, D.nbytes),
    )
    try:
        for _ in range(repeats):
            _poison(rt, D)
            rb.run()
            rt.sync()
            out = D.read()
            if first is None:
                first = out
            else:
                check(first, out)
    finally:
        rt.sync()
        rb.free()
    return first


@pytest.mark.parametrize("label", sorted(_CASES))
def test_shipped_pinned_kernel_matches_the_reference(cache, rt, label):
    where, cmd = _CASES[label]
    _compiled(cache, label)
    # A tail split's full-tile count is the table problem's own.
    plan = _plan(label, cmd if "/full" in label else _cut_depth(cmd))
    A, Bt, D, a_f32, b_f32 = _operands(plan.direction, plan.problem, 0)
    bits = _run(plan, cache, rt, A, Bt, D)
    r = _check(bits, _ref(plan.direction, plan.problem, a_f32, b_f32))
    assert r["nan"] == 0, f"{where}: unwritten output"
    assert r["rel_err"] < 5e-2, where
    assert r["mean_rel"] < 1e-2, where


# The y-ring kernels whose ring is exactly the A tile (input width 130): the
# geometry where a stray store into a ring slot races the first tile's load.
_YRING = sorted(lab for lab in _CASES if "-xyr130-" in lab and lab.startswith("dgrad-"))
# The race showed on a small fraction of calls; enough launches to see it.
_YRING_REPEATS = 400


@pytest.mark.parametrize("label", _YRING)
def test_yring_dgrad_is_bitwise_repeatable(cache, rt, label):
    """The y-ring dgrad stages input rows in an LDS ring that no other store
    may touch: repeated launches on the table problem give the same bits."""
    where, cmd = _CASES[label]
    _compiled(cache, label)
    plan = _plan(label, cmd)
    A, Bt, D, _, _ = _operands(plan.direction, plan.problem, 1)
    bad = []

    def same(first, out):
        if not np.array_equal(out, first):
            bad.append(int((out != first).sum()))

    _run(plan, cache, rt, A, Bt, D, repeats=_YRING_REPEATS, check=same)
    assert (
        not bad
    ), f"{where}: {len(bad)} of {_YRING_REPEATS - 1} launches differ {bad[:8]}"


def test_the_tables_name_yring_kernels():
    assert _YRING
