# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every shipped conv kernel, launched and checked on its own.

One test item per record of the grouped-convolution instance catalogs
(``dispatch/grouped_convolution_instances/<arch>_<direction>.json``), so a
record added to a catalog is a test here with no other change, and sharding
(``ROCKE_TEST_SHARD``) splits the catalogs item by item. Each item takes its
instance through :mod:`builders.common.conv_instances`: the small shapes the
dispatcher admits it on (the smallest, then one spanning two workgroups on
every grid axis), the pinned dispatch and its launch plan, every kernel of the
plan compiled, run on the GPU, and every output element compared with the
float64 CPU reference within its own forward-error bound
(:func:`builders.common.conv_instances.judge`); fp32 and tf32 inputs keep the
peak-relative ``--verify`` bound of the conv drivers
(:func:`benchmarks.common.benchmark_implicit_gemm_conv.verify_tol`,
:func:`benchmarks.common.direct_kernel_sweep.direct_verify_tol`).

An output the plan writes whole starts as NaN bytes, so an element it never
writes fails; one it accumulates into starts at zero, as the plan requires,
and an all-zero output fails, as does an all-zero reference.

An instance of another arch than the GPU present skips, naming the lane of its
GPU. Select instances with ``-k <id or hash>``, or with
``ROCKE_CONV_INSTANCE_IDS=<file>``, a file of instance ids or labels (one per
line, ``#`` comments), which keeps only those (an id the catalogs do not hold
is a collection error).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from builders.common import conv_instances as ci

#: A file of instance ids (or labels) to run, one per line.
IDS_ENV = "ROCKE_CONV_INSTANCE_IDS"


def _selected_instances() -> list[ci.ConvInstance]:
    every = ci.instances()
    path = os.environ.get(IDS_ENV, "").strip()
    if not path:
        return every
    wanted = ci.read_instance_ids(Path(path))
    known = {inst.id for inst in every} | {inst.label for inst in every}
    unknown = sorted(wanted - known)
    if unknown:
        raise pytest.UsageError(
            f"{IDS_ENV}={path} names instances no catalog holds: {unknown[:5]}"
        )
    return [inst for inst in every if inst.id in wanted or inst.label in wanted]


INSTANCES = _selected_instances()
#: What an empty selection collects as: one skipped item that says why (an
#: empty parameter set would skip without a reason, as ``NOTSET``). A
#: ``--changed`` run whose diff touches no instance lands here, as it should.
_EMPTY_SELECTION = pytest.param(
    None,
    id="empty-selection",
    marks=pytest.mark.skip(
        reason=f"the selection is empty: {IDS_ENV} names no instance"
    ),
)


def _tolerance(instance: ci.ConvInstance) -> float:
    """The ``--verify`` bound of the instance's family and dtype: the
    peak-relative bound where :func:`builders.common.conv_instances.error_bound`
    has no per-element one (fp32 and tf32 inputs)."""
    if instance.identity.is_direct:
        from benchmarks.common.direct_kernel_sweep import direct_verify_tol

        return direct_verify_tol(instance.dtype, instance.arch)
    from benchmarks.common.benchmark_implicit_gemm_conv import verify_tol

    return verify_tol(instance.dtype, instance.arch)


def _reproduce(instance: ci.ConvInstance) -> str:
    return (
        f"python -m pytest tests/{Path(__file__).name} "
        f"-k {instance.identity.stable_hash()[:10]}"
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "instance",
    INSTANCES or [_EMPTY_SELECTION],
    ids=lambda inst: inst.id,
)
def test_instance_matches_reference(instance):
    from rocke.tests.gpu import current_device_arch_in

    current_device_arch_in((instance.arch,), subject=instance.id)
    shapes = ci.smallest_shapes(instance)
    failures = []
    for shape in shapes:
        built = ci.build(instance, shape)
        inputs = ci.make_inputs(instance, shape)
        got = ci.run(ci.compile(built), inputs)
        verdict = ci.judge(built, inputs, got, tol=_tolerance(instance))
        if not verdict.passed:
            failures.append(f"{shape.short()}: {verdict.why}")
    assert not failures, (
        f"{instance.label} on {len(failures)} of {len(shapes)} shapes:\n"
        + "\n".join(failures)
        + f"\nreproduce: {_reproduce(instance)}"
    )


# ---------------------------------------------------------------------------
# The harness itself (host only)
# ---------------------------------------------------------------------------


def test_instance_ids_are_unique():
    every = ci.instances()
    assert every, "no catalog instances found"
    ids = [inst.id for inst in every]
    assert len(set(ids)) == len(ids)
    hashes = [inst.identity.stable_hash()[:10] for inst in every]
    assert len(set(hashes)) == len(hashes), "the -k hash no longer names one item"


def test_compare_refuses_unwritten_and_zero_outputs():
    rng = np.random.default_rng(0)
    ref = rng.uniform(-1.0, 1.0, (2, 3, 3, 4))
    assert ci.compare(ref.copy(), ref, tol=5e-2).passed
    unwritten = ref.copy()
    unwritten[1, 2, 2, 3] = np.nan
    assert not ci.compare(unwritten, ref, tol=5e-2).passed
    assert not ci.compare(np.zeros_like(ref), ref, tol=5e-2).passed
    # A reference of zeros matches an untouched zeroed output: refused.
    assert not ci.compare(np.zeros_like(ref), np.zeros_like(ref), tol=5e-2).passed
    off = ref.copy()
    off[0, 0, 0, 0] += 1.0
    assert not ci.compare(off, ref, tol=5e-2).passed


def test_id_file_selects_by_id_or_label(tmp_path):
    first, second = ci.instances()[:2]
    path = tmp_path / "ids.txt"
    path.write_text(f"# touched\n{first.id}\n\n{second.label}  # by label\n")
    assert ci.read_instance_ids(path) == {first.id, second.label}
    assert ci.instance_by_id(first.id) == first
    assert ci.instance_by_id(second.label) == second


class _NoInstance(Exception):
    """No catalog instance of a kind a block of the test below needs."""


def _first(arch: str, direction: str, algorithm: str, accept) -> ci.ConvInstance:
    for inst in ci.catalog_instances(arch, direction):
        if inst.algorithm == algorithm and accept(inst):
            return inst
    raise _NoInstance(f"{arch} {direction} {algorithm}")


@contextlib.contextmanager
def _block(missing: list[str]):
    """One block of the test below: a kind of instance the catalogs no longer
    hold ends this block only, and is named when the test skips at its end."""
    try:
        yield
    except _NoInstance as gone:
        missing.append(str(gone))


def test_second_shape_reaches_past_the_first_tile():
    """The paths a smallest shape never enters: a K loop past its first
    tile, an input channel offset with ``cpg != kpg``, one axis' stride or
    dilation used on the other, a split-K launch, a second channel chunk, a
    second row tile of one image, a tile's halo row, the rows past every
    filter window. Each planted in a kernel passed on the smallest shapes
    (the last is a real gap of the patch dgrad instances).

    A kind of instance no catalog holds any more skips its block alone; the
    test then skips at its end, naming the kinds."""
    missing: list[str] = []

    # Implicit-GEMM forward with a K tile wider than a 3x3 tap of one channel.
    with _block(missing):
        inst = _first(
            "gfx950",
            "fwd",
            "implicit_gemm",
            lambda i: i.identity.tile_k > 9 and i.identity.group_merge == 1,
        )
        s = ci.smallest_shapes(inst)[-1]
        assert s.cpg * s.Y * s.X > inst.identity.tile_k, s.short()
        assert s.cpg != s.kpg, s.short()
        assert s.stride_h != s.stride_w and s.dilation_h != s.dilation_w, s.short()
        assert s.Hi != s.Wi, s.short()

    # A split-capable implicit-GEMM wgrad binary is launched split.
    with _block(missing):
        inst = _first(
            "gfx950",
            "wgrad",
            "implicit_gemm",
            lambda i: i.identity.split_k > 1 and not i.identity.two_stage,
        )
        s = ci.smallest_shapes(inst)[-1]
        assert ci.build(inst, s).plan.split_k >= 2, s.short()

    # Direct non-grouped: two input channel chunks.
    with _block(missing):
        inst = _first(
            "gfx950",
            "fwd",
            "direct_nongrouped",
            lambda i: "split_c" not in json.loads(i.identity.knobs),
        )
        s = ci.smallest_shapes(inst)[-1]
        assert s.C > json.loads(inst.identity.knobs)["ck"], s.short()

    # Implicit-GEMM dgrad: a full M tile ending inside an image row with the
    # next row in the image; at stride 2 without padding, input rows past
    # every filter window (their dX is zero and has to be written).
    with _block(missing):
        seen = 0
        for inst in ci.catalog_instances("gfx950", "dgrad"):
            if inst.algorithm != "implicit_gemm":
                continue
            seen += 1
            s = ci.smallest_shapes(inst)[-1]
            if inst.record.get("dy_halo"):
                tm = inst.identity.tile_m
                assert s.Hi * s.Wi > tm + s.Wi + 1 and tm % s.Wi, (inst.id, s.short())
            if inst.record.get("patch") and ci.admits(inst, replace(s, Wi=s.Wi + 1))[0]:
                assert (s.Hi - s.Y) % s.stride_h or (s.Wi - s.X) % s.stride_w, (
                    inst.id,
                    s.short(),
                )
        if not seen:
            raise _NoInstance("gfx950 dgrad implicit_gemm")

    # A family probed on one-column images: every filter tap reads the image.
    with _block(missing):
        inst = _first(
            "gfx950",
            "wgrad",
            "direct_wgrad_dw_mfma",
            lambda i: json.loads(i.identity.knobs).get("unfold_n", 1) > 1,
        )
        s = ci.smallest_shapes(inst)[-1]
        assert s.Wi >= (s.X + 1) // 2 and s.Hi >= (s.Y + 1) // 2, s.short()

    # Implicit-GEMM dgrad on any geometry, and patch dgrad: some dX row or
    # column that no filter window covers (its zero has to be stored).
    def uncovered(size, filt, stride, pad, dil):
        out = (size + 2 * pad - (filt - 1) * dil - 1) // stride + 1
        read = {o * stride - pad + t * dil for o in range(out) for t in range(filt)}
        return any(r not in read for r in range(size))

    with _block(missing):
        seen = 0
        for inst in ci.catalog_instances("gfx950", "dgrad"):
            rec = inst.record
            if inst.algorithm != "implicit_gemm" or (
                "stride" in rec and not rec.get("patch")
            ):
                continue
            seen += 1
            assert any(
                uncovered(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h)
                or uncovered(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w)
                for s in ci.smallest_shapes(inst)
            ), inst.id
        if not seen:
            raise _NoInstance("gfx950 dgrad implicit_gemm (any geometry)")

    # Windowed depthwise dgrad: two row tiles of one image.
    with _block(missing):
        inst = _first("gfx950", "dgrad", "direct_depthwise_dgrad_win", lambda i: True)
        s = ci.smallest_shapes(inst)[-1]
        assert s.Hi > json.loads(inst.identity.knobs)["block_h"], s.short()

    if missing:
        pytest.skip(f"no catalog instance of: {', '.join(missing)}")


def _rounded(values: np.ndarray, dtype: str) -> np.ndarray:
    from rocke.numeric import storage

    return storage.decode(storage.encode(values, dtype), dtype)


def test_element_bound_sees_what_a_peak_bound_cannot():
    """A correctly rounded output passes its per-element bound; zeroing the
    tenth of the elements with the smallest magnitude, or truncating instead
    of rounding to nearest, fails it (both pass 5e-2 peak-relative)."""
    rng = np.random.default_rng(1)
    a = rng.uniform(-1, 1, (4096, 64))
    b = rng.uniform(-1, 1, (64,))
    ref = a @ b
    mag = np.abs(a) @ np.abs(b)
    for dtype in ("fp16", "bf16"):
        u = ci.UNIT_ROUNDOFF[dtype]
        bound = (
            ci.BOUND_SAFETY * (u * np.abs(ref) + 64 * ci.UNIT_ROUNDOFF["fp32"] * mag)
            + ci.SMALLEST_NORMAL[dtype]
        )
        rounded = _rounded(np.float32(ref), dtype)
        assert ci.compare_to_bound(rounded, ref, bound).passed, dtype
        holes = rounded.copy()
        holes[np.argsort(np.abs(ref))[: ref.size // 10]] = 0.0
        assert ci.compare(holes, ref, tol=5e-2).passed
        assert not ci.compare_to_bound(holes, ref, bound).passed, dtype
        if dtype == "bf16":
            bits = np.float32(ref).view(np.uint32) & np.uint32(0xFFFF0000)
            truncated = bits.view(np.float32).astype(np.float64)
            assert ci.compare(truncated, ref, tol=5e-2).passed
            assert not ci.compare_to_bound(truncated, ref, bound).passed
    # The refusals stay: an unwritten element, an all-zero output.
    unwritten = rounded.copy()
    unwritten[7] = np.nan
    assert not ci.compare_to_bound(unwritten, ref, bound).passed
    assert not ci.compare_to_bound(np.zeros_like(ref), ref, bound).passed


def test_a_missing_family_skips_only_its_own_block(monkeypatch):
    """A family gone from the catalogs skips the test at the end, after every
    other block ran (the last block's depthwise dgrad instance is reached)."""
    real = ci.catalog_instances
    monkeypatch.setattr(
        ci,
        "catalog_instances",
        lambda arch, direction: [
            i for i in real(arch, direction) if i.algorithm != "direct_nongrouped"
        ],
    )
    reached = []
    smallest = ci.smallest_shapes
    monkeypatch.setattr(
        ci,
        "smallest_shapes",
        lambda inst: reached.append(inst.algorithm) or smallest(inst),
    )
    with pytest.raises(pytest.skip.Exception, match="direct_nongrouped"):
        test_second_shape_reaches_past_the_first_tile()
    assert "direct_depthwise_dgrad_win" in reached
    assert "direct_wgrad_dw_mfma" in reached


def _without_runner_state(environ):
    """The environment of a pytest run of its own: a runner's shard, plugins
    and records folder would deselect or record the single item it looks at."""
    drop = ("ROCKE_TEST_SHARD", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
    return {
        k: v
        for k, v in environ.items()
        if k not in drop and not k.startswith("ROCKE_RUN_RECORDS")
    }


def test_an_empty_id_file_is_a_skip_that_says_so(tmp_path):
    """``--changed`` of a diff touching no instance names an empty id file:
    the per-instance test skips, saying the selection is empty."""
    ids = tmp_path / "ids.txt"
    ids.write_text("# nothing touched\n")
    command = [
        sys.executable,
        "-m",
        "pytest",
        str(Path(__file__)),
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "-k",
        "test_instance_matches_reference",
    ]
    done = subprocess.run(
        command,
        cwd=Path(__file__).parent.parent,
        env={**_without_runner_state(os.environ), IDS_ENV: str(ids)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 skipped" in done.stdout, done.stdout
    assert "the selection is empty" in done.stdout, done.stdout


def test_run_frees_what_it_allocated_when_an_allocation_fails(monkeypatch):
    """The buffers allocated before the failing one are freed."""
    import rocke.runtime
    from rocke.runtime import hip_module

    class Runtime:
        allocated: list[int] = []
        freed: list[int] = []

        def alloc(self, nbytes):
            if len(self.allocated) == 2:
                raise MemoryError("out of device memory")
            self.allocated.append(len(self.allocated) + 1)
            return self.allocated[-1]

        def free(self, ptr):
            self.freed.append(ptr)

    monkeypatch.setattr(hip_module, "Runtime", Runtime)
    monkeypatch.setattr(rocke.runtime, "synchronize_and_release", lambda *_: None)
    inst = ci.instances()[0]
    shape = ci.smallest_shapes(inst)[0]
    built = ci.build(inst, shape)
    inputs = ci.make_inputs(inst, shape)
    with pytest.raises(MemoryError):
        ci.run(SimpleNamespace(built=built, code_objects={}), inputs)
    assert Runtime.allocated == [1, 2]
    assert sorted(Runtime.freed) == [1, 2]
