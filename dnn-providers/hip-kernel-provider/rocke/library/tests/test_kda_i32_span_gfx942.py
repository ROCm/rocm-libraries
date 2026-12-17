# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx942 chunkwise KDA kernels index global tensors with i32 element offsets,
so their host launches and the dispatcher refuse a shape whose span wraps, as the
gfx950 ones do (``kernels.common.kda_i32_span``). Pure Python: nothing compiles."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# The gfx942 split builder imports its siblings as top-level modules (it is run as
# a script), so its directory has to be on sys.path.
_BUILDERS = Path(__file__).resolve().parents[1] / "builders" / "gfx942" / "kda"
if str(_BUILDERS) not in sys.path:
    sys.path.insert(0, str(_BUILDERS))

from builders.gfx942.kda import (
    kda_chunk_fused,
    kda_chunk_prep,
    kda_chunk_split,
    manifest,
)  # noqa: E402
from dispatch.kda import KdaRequest
from dispatch.kda import gfx942 as kda_gfx942
from kernels.common.kda_i32_span import (
    I32_MAX,
    check_i32_index_span,
    i32_span_verdict,
)
from kernels.gfx942.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
)

from ._kda_workspace_cases import (
    KINDS,
    TILES,
    broken_workspace,
    refusal_pattern,
    right_workspace,
)


def test_gfx942_kernels_index_global_tensors_with_i32():
    """The reason for the guard: every global GEP of the gfx942 kernels takes an
    i32 element index."""
    import re

    from kernels.gfx942.kda_chunkwise import (
        build_kda_chunk_fused,
        build_kda_chunk_prep,
        build_kda_chunk_scan,
    )
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    for build, spec in (
        (build_kda_chunk_prep, KdaChunkPrepSpec()),
        (build_kda_chunk_fused, KdaChunkFusedSpec()),
        (build_kda_chunk_scan, KdaChunkScanSpec()),
    ):
        ll = lower_kernel_to_llvm(
            build(spec, arch="gfx942"), arch="gfx942", backend="python"
        )
        types = {
            m.group(1)
            for line in ll.splitlines()
            if "getelementptr" in line and "addrspace(1)" in line
            for m in [re.search(r"ptr addrspace\(1\) [^,]+, (i\d+) ", line)]
            if m
        }
        assert types == {"i32"}, (build.__name__, types)


def test_prep_launch_refuses_i32_overflow_before_compiling():
    # Packed tiles [NT, C*DK]: 524288 * 16 * 256 == 2**31 (default prep: C=16, DK=128 -> use 1048576).
    spec = KdaChunkPrepSpec()
    c, dk = spec.tile.chunk, spec.head_k
    over = I32_MAX // (c * dk) + 1
    fake_q = SimpleNamespace(shape=(over, c * dk))
    with pytest.raises(ValueError, match="i32"):
        kda_chunk_prep.run_prep(spec, fake_q, None, None, None, None, 1.0)
    # Exactly at the limit the span check passes (the same call the launch makes).
    at = I32_MAX // (c * dk)
    assert (
        check_i32_index_span(num_tiles=at, chunk=c, head_k=dk, head_v=0)
        == at * c * dk
        <= I32_MAX
    )


def test_fused_launch_refuses_i32_overflow_before_compiling():
    spec = KdaChunkFusedSpec()
    c, dk, dv = spec.tile.chunk, spec.head_k, spec.head_v
    width = max(dk, dv, c)
    # bh * nc * c * width == 2**31 exactly (a power of two), one past I32_MAX.
    nc = 64
    bh = (1 << 31) // (nc * c * width)
    with pytest.raises(ValueError, match="i32"):
        kda_chunk_fused.run_fused(
            spec, None, None, None, None, None, None, None, 1.0, bh=bh, nc=nc
        )
    assert (
        check_i32_index_span(bh=bh - 1, nc=nc, chunk=c, head_k=dk, head_v=dv) <= I32_MAX
    )


def test_scan_launch_refuses_i32_overflow_before_compiling():
    spec = KdaChunkScanSpec()
    c, dk, dv = spec.tile.chunk, spec.head_k, spec.head_v
    width = max(dk, dv, c)
    nc = 64
    bh = (1 << 31) // (nc * c * width)
    with pytest.raises(ValueError, match="i32"):
        kda_chunk_split.run_scan(spec, None, None, None, None, bh=bh, nc=nc)
    assert (
        check_i32_index_span(bh=bh - 1, nc=nc, chunk=c, head_k=dk, head_v=dv) <= I32_MAX
    )


def test_state_span_is_refused_on_its_own():
    """State [BH, DV, DK] can wrap with tiny T (nc=1): the launch refuses it by name."""
    spec = KdaChunkScanSpec()
    dv, dk = spec.head_v, spec.head_k
    bh = I32_MAX // (dv * dk) + 1
    with pytest.raises(ValueError, match=r"state \(DV\*DK\)"):
        kda_chunk_split.run_scan(spec, None, None, None, None, bh=bh, nc=1)


def _stub(shape, dtype=np.uint16):
    """A host array's shape and dtype, with no storage behind it."""
    return SimpleNamespace(shape=tuple(shape), dtype=np.dtype(dtype))


def _dense_stubs(b, h, t, dk, dv):
    return (
        _stub((b, h, t, dk)),
        _stub((b, h, t, dk)),
        _stub((b, h, t, dv)),
        _stub((b, h, t, dk), np.float32),
        _stub((b, h, t), np.float32),
    )


class _Reached(Exception):
    """Raised by a patched step after the guard, to prove the guard admitted."""


def _reach(*_args, **_kwargs):
    raise _Reached


def test_partitioned_launch_counts_every_v_partition(monkeypatch):
    """The dense launch packs [B, H, T, D] into V partitions (BH * parts streams).

    256 * 32 * 1024 * 128 = 2**30 fits densely, so only the partition count
    (two 64-channel partitions of DV=128) takes the packed span to 2**31: the
    guard refuses that before packing, and admits the same shape at one
    partition (DV=64)."""
    spec = KdaChunkFusedSpec()
    b, h, t, dk = 256, 32, 1024, spec.head_k
    assert b * h * t * dk < 2**31 <= b * h * 2 * t * dk
    with pytest.raises(ValueError, match="i32"):
        kda_chunk_fused.PartitionedLaunch(
            spec, *_dense_stubs(b, h, t, dk, 2 * spec.head_v)
        )
    monkeypatch.setattr(kda_chunk_fused, "pack_v_partitions", _reach)
    with pytest.raises(_Reached):
        kda_chunk_fused.PartitionedLaunch(spec, *_dense_stubs(b, h, t, dk, spec.head_v))


@pytest.mark.parametrize(
    "field, shape_or_dtype",
    [
        ("q", (1, 2, 32, 64)),  # head_k disagrees with the spec
        ("k", (1, 2, 32, 64)),
        ("g", np.uint16),  # fp32 gate passed as bf16 bits
        ("beta", (1, 2, 16)),
    ],
)
def test_partitioned_launch_checks_tensors_against_the_spec(field, shape_or_dtype):
    spec = KdaChunkFusedSpec()
    q, k, v, g, beta = _dense_stubs(1, 2, 32, spec.head_k, 128)
    got = dict(q=q, k=k, v=v, g=g, beta=beta)
    bad = got[field]
    got[field] = (
        _stub(shape_or_dtype, bad.dtype)
        if isinstance(shape_or_dtype, tuple)
        else _stub(bad.shape, shape_or_dtype)
    )
    with pytest.raises(ValueError, match=field):
        kda_chunk_fused.PartitionedLaunch(spec, **got)


def test_partitioned_launch_refuses_a_ragged_or_unpartitionable_shape():
    spec = KdaChunkFusedSpec()
    with pytest.raises(ValueError, match="multiple of chunk"):
        kda_chunk_fused.PartitionedLaunch(
            spec, *_dense_stubs(1, 2, 33, spec.head_k, 128)
        )
    with pytest.raises(ValueError, match="multiple of the partition head_v"):
        kda_chunk_fused.PartitionedLaunch(
            spec, *_dense_stubs(1, 2, 32, spec.head_k, 96)
        )


def test_fused_launch_refuses_a_device_array_smaller_than_the_spec():
    spec = KdaChunkFusedSpec()
    c, dk = spec.tile.chunk, spec.head_k
    short = _stub((1, c * (dk - 8)))
    with pytest.raises(ValueError, match="q holds"):
        kda_chunk_fused.run_fused(
            spec, short, None, None, None, None, None, None, 1.0, bh=1, nc=1
        )


def _dev_stub(shape, dtype, itemsize):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=dtype,
        nbytes=int(np.prod(shape, dtype=np.int64)) * itemsize,
    )


def test_direct_device_launches_refuse_wrong_dtype():
    """A same-numel bf16 DeviceArray passed where the kernel reads/writes f32
    (g, beta, ht, h0) has half the required bytes; direct run_* entry points
    must refuse wrong dtypes and short byte capacity before launching."""
    fused = KdaChunkFusedSpec()
    c, dk, dv = fused.tile.chunk, fused.head_k, fused.head_v
    with pytest.raises(ValueError, match="g dtype"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            _dev_stub((1, c * dk), "bf16", 2),
            None,
            None,
            None,
            None,
            1.0,
            bh=1,
            nc=1,
        )
    with pytest.raises(ValueError, match="beta dtype"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            None,
            _dev_stub((1, c), "bf16", 2),
            None,
            None,
            None,
            1.0,
            bh=1,
            nc=1,
        )
    with pytest.raises(ValueError, match="ht dtype"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            None,
            None,
            None,
            None,
            _dev_stub((1, dv * dk), "bf16", 2),
            1.0,
            bh=1,
            nc=1,
        )
    with pytest.raises(ValueError, match="bytes"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            _dev_stub((1, c * dk), "fp32", 2),
            None,
            None,
            None,
            None,
            1.0,
            bh=1,
            nc=1,
        )
    prep = KdaChunkPrepSpec()
    with pytest.raises(ValueError, match="g dtype"):
        kda_chunk_prep.run_prep(
            prep,
            _dev_stub((1, prep.tile.chunk * prep.head_k), "bf16", 2),
            None,
            _dev_stub((1, prep.tile.chunk * prep.head_k), "bf16", 2),
            None,
            None,
            1.0,
        )
    scan = KdaChunkScanSpec()
    with pytest.raises(ValueError, match="ht dtype"):
        kda_chunk_split.run_scan(
            scan,
            None,
            None,
            None,
            _dev_stub((1, scan.head_v * scan.head_k), "bf16", 2),
            bh=1,
            nc=1,
        )
    with pytest.raises(ValueError, match="v dtype"):
        kda_chunk_split.run_scan(
            scan,
            None,
            _dev_stub((1, scan.tile.chunk * scan.head_v), "fp32", 4),
            None,
            None,
            bh=1,
            nc=1,
        )


def _ws_stub(num_tiles, chunk, head_k):
    return {
        "a": _dev_stub((num_tiles, chunk, chunk), "bf16", 2),
        "gk": _dev_stub((num_tiles, chunk, head_k), "bf16", 2),
        "gq": _dev_stub((num_tiles, chunk, head_k), "bf16", 2),
        "aqk": _dev_stub((num_tiles, chunk, chunk), "bf16", 2),
        "kt": _dev_stub((num_tiles, head_k, chunk), "bf16", 2),
        "dec": _dev_stub((num_tiles, head_k), "fp32", 4),
    }


def test_direct_prep_and_scan_refuse_undersized_or_missing_workspace():
    prep = KdaChunkPrepSpec()
    c, dk = prep.tile.chunk, prep.head_k
    q = _dev_stub((2, c * dk), "bf16", 2)
    k = _dev_stub((2, c * dk), "bf16", 2)
    g = _dev_stub((2, c * dk), "fp32", 4)
    beta = _dev_stub((2, c), "fp32", 4)
    with pytest.raises(ValueError, match="ws"):
        kda_chunk_prep.run_prep(prep, q, k, g, beta, None, 1.0)
    with pytest.raises(ValueError, match="a holds"):
        kda_chunk_prep.run_prep(prep, q, k, g, beta, _ws_stub(1, c, dk), 1.0)
    scan = KdaChunkScanSpec()
    dv = scan.head_v
    v = _dev_stub((2, c * dv), "bf16", 2)
    o = _dev_stub((2, c * dv), "bf16", 2)
    ht = _dev_stub((1, dv * dk), "fp32", 4)
    with pytest.raises(ValueError, match="a holds"):
        kda_chunk_split.run_scan(scan, _ws_stub(1, c, dk), v, o, ht, bh=1, nc=2)


def _direct_launch(entry):
    """``(launch(ws), chunk, head_k, num_tiles)`` for the direct ``run_prep`` or
    ``run_scan``: every operand but the workspace is right, so only ``ws`` can be
    refused."""
    if entry == "prep":
        spec = KdaChunkPrepSpec()
        c, dk = spec.tile.chunk, spec.head_k
        q = _dev_stub((2, c * dk), "bf16", 2)
        k = _dev_stub((2, c * dk), "bf16", 2)
        g = _dev_stub((2, c * dk), "fp32", 4)
        beta = _dev_stub((2, c), "fp32", 4)

        def launch(ws):
            kda_chunk_prep.run_prep(spec, q, k, g, beta, ws, 1.0)

        return launch, c, dk, 2
    spec = KdaChunkScanSpec()
    c, dk, dv = spec.tile.chunk, spec.head_k, spec.head_v
    v = _dev_stub((2, c * dv), "bf16", 2)
    o = _dev_stub((2, c * dv), "bf16", 2)
    ht = _dev_stub((1, dv * dk), "fp32", 4)

    def launch(ws):
        kda_chunk_split.run_scan(spec, ws, v, o, ht, bh=1, nc=2)

    return launch, c, dk, 2


@pytest.fixture
def no_launcher(monkeypatch):
    """A workspace that passes the guard reaches the launcher: stand in for it."""
    monkeypatch.setattr(kda_chunk_prep, "make_launcher", _reach)
    monkeypatch.setattr(kda_chunk_split, "make_launcher", _reach)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("entry", ["prep", "scan"])
def test_direct_launches_refuse_every_broken_workspace_tile(
    no_launcher, entry, tile, kind
):
    """Every tile ``check_tiles`` inspects, in every way it refuses one (absent,
    None, too few elements, wrong dtype, too few bytes), through both direct
    entry points, with the refusal's whole text."""
    launch, c, dk, nt = _direct_launch(entry)
    ws, text = broken_workspace(tile, kind, nt, c, dk)
    with pytest.raises(ValueError, match=refusal_pattern(text)):
        launch(ws)


@pytest.mark.parametrize("entry", ["prep", "scan"])
def test_direct_launches_refuse_a_missing_or_unindexable_workspace(no_launcher, entry):
    launch, *_ = _direct_launch(entry)
    with pytest.raises(
        ValueError, match=r"^ws \(ChunkTiles workspace\) must not be None$"
    ):
        launch(None)
    # Not a mapping: ws[name] raises TypeError, which is the missing-tile refusal.
    with pytest.raises(
        ValueError, match=refusal_pattern("ws is missing required tile 'a'")
    ):
        launch(3)


@pytest.mark.parametrize("entry", ["prep", "scan"])
def test_direct_launches_admit_a_workspace_that_is_right_or_larger(no_launcher, entry):
    """The guard refuses only what the kernel would over-reach: a workspace for
    exactly the launch's tiles, or for more, reaches the launcher."""
    launch, c, dk, nt = _direct_launch(entry)
    for tiles in (nt, nt + 3):
        with pytest.raises(_Reached):
            launch(right_workspace(tiles, c, dk))


def _manifest(spec, logical_head_v=128):
    return {
        "chunk": spec.tile.chunk,
        "head_k": spec.head_k,
        "head_v": spec.head_v,
        "logical_head_v": logical_head_v,
        "args_signature": [],
        "threads_per_block": spec.tile.block_size,
    }


def test_manifest_runner_refuses_i32_overflow_before_generating_inputs(monkeypatch):
    """The run_manifest path builds the same V-partitioned launch: 256 * 32
    heads, two partitions, T=1024, DK=128 is exactly 2**31; 255 fits."""
    spec = KdaChunkFusedSpec()
    # Patched first, so a missing guard fails fast instead of generating ~GBs.
    monkeypatch.setattr(manifest, "dense_inputs", _reach)
    with pytest.raises(ValueError, match="i32"):
        manifest.run_kda_fused_manifest_problem(_manifest(spec), (256, 32, 1024), False)
    with pytest.raises(_Reached):
        manifest.run_kda_fused_manifest_problem(_manifest(spec), (255, 32, 1024), False)


@pytest.mark.parametrize(
    "bad",
    [
        dict(batch=2.9),
        dict(tseq=64.0),
        dict(head_k=128.9),
        dict(heads="32"),
        dict(batch=True),
        dict(head_v=False),
        dict(batch=-4),
        dict(tseq=-64),
        dict(head_k=-128),
        dict(chunk=-32),
        dict(kv_group=0),
        dict(kv_group=-1),
        dict(kv_group=1.0),
    ],
    ids=repr,
)
def test_span_check_takes_exact_non_negative_int_extents(bad):
    """``int(...)`` would truncate floats, parse strings and let a negative
    extent form a negative span below I32_MAX: all are refused instead."""
    kw = dict(batch=2, heads=32, tseq=64, head_k=128, head_v=128, chunk=32)
    assert check_i32_index_span(**kw) > 0
    with pytest.raises(ValueError):
        check_i32_index_span(**{**kw, **bad})
    # The dispatcher form refuses rather than raising.
    ok, why = i32_span_verdict(**{**kw, **bad})
    assert not ok and why


def test_span_check_keeps_the_zero_sentinels_and_numpy_ints():
    assert check_i32_index_span(bh=2, head_k=128, head_v=128, chunk=0) == 2 * 128 * 128
    assert check_i32_index_span(num_tiles=np.int64(4), chunk=32, head_k=128, head_v=0)


def test_span_check_refuses_a_ragged_sequence():
    """T % C != 0 would silently drop the tail chunk; nc must cover T exactly."""
    with pytest.raises(ValueError, match="not a multiple of chunk"):
        check_i32_index_span(bh=8, tseq=100, chunk=32, head_k=128, head_v=128)
    with pytest.raises(ValueError, match="not a multiple of chunk"):
        check_i32_index_span(
            batch=1, heads=8, tseq=100, chunk=32, head_k=128, head_v=128
        )
    with pytest.raises(ValueError, match="do not cover"):
        check_i32_index_span(bh=8, nc=3, tseq=128, chunk=32, head_k=128, head_v=128)
    assert check_i32_index_span(bh=8, nc=4, tseq=128, chunk=32, head_k=128, head_v=128)


def _request(batch, algorithm=""):
    # head_v 128 is two 64-channel partitions: 64 streams per batch item.
    return KdaRequest(
        batch=batch,
        num_heads=32,
        seqlen=1024,
        arch="gfx942",
        head_k=128,
        head_v=128,
        chunk_size=16,
        algorithm=algorithm,
    )


@pytest.mark.parametrize(
    "candidate, algorithm",
    [
        (kda_gfx942._fused_candidate, "chunk_fused"),
        (kda_gfx942._prep_candidate, "chunk_prep"),
        (kda_gfx942._scan_candidate, "chunk_scan"),
    ],
)
def test_dispatcher_admits_below_and_refuses_at_the_i32_boundary(candidate, algorithm):
    """255 * 64 streams * 1024 * 128 = 2**31 - 2**23 fits; 256 is exactly 2**31."""
    cand = candidate()
    ok, why = cand.admits(_request(255, algorithm))
    assert ok, why
    for bad in (256, 1025):
        ok, why = cand.admits(_request(bad, algorithm))
        assert not ok and "i32" in why, why
