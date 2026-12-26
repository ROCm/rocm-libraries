# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx950 chunkwise KDA host launches refuse, before uploading anything, a
shape whose i32 span wraps, a ragged sequence and tensors that disagree with the
spec the kernel is compiled against. Stub arrays carry only shape and dtype:
nothing compiles, allocates or launches."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from rocke.core.dtypes import dtype_info
from rocke.numeric import storage

from builders.gfx950.kda import kda_chunk_fused, kda_chunk_prep, kda_chunk_split
from builders.common.kda_host import check_device_numel
from kernels.gfx950.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
)

from ._kda_workspace_cases import (
    KINDS,
    TILES,
    broken_workspace,
    refusal_pattern,
    right_workspace,
)


def _stub(shape, dtype=np.uint16):
    return SimpleNamespace(shape=tuple(shape), dtype=np.dtype(dtype))


class _Reached(Exception):
    """Raised by a patched step after the guard, to prove the guard admitted."""


def _reach(*_args, **_kwargs):
    raise _Reached


def _dense(b, h, t, dk, dv):
    return (
        _stub((b, h, t, dk)),
        _stub((b, h, t, dk)),
        _stub((b, h, t, dv)),
        _stub((b, h, t, dk), np.float32),
        _stub((b, h, t), np.float32),
    )


def _raw(spec, b, t, h):
    io = storage.host_dtype(dtype_info(spec.dtype).name)
    gate = storage.host_dtype(
        dtype_info(
            kda_chunk_split.g_elem_dtype(kda_chunk_split.prep_spec_of(spec, raw=True))
        ).name
    )
    dk, dv = spec.head_k, spec.head_v
    return dict(
        q=_stub((b, t, h, dk), io),
        k=_stub((b, t, h, dk), io),
        v=_stub((b, t, h, dv), io),
        g=_stub((b, t, h, dk), gate),
        beta=_stub((b, t, h), np.float32),
        a_log=_stub((h,), np.float32),
        dt_bias=_stub((h * dk,), np.float32),
    )


def _split_spec():
    return KdaChunkScanSpec(tile=KdaTileSpec(chunk=32))


# 32 heads * T=1024 * D=128 is 2**22 per batch item: B=512 is exactly 2**31.
_H, _T, _OVER, _FITS = 32, 1024, 512, 511


@pytest.mark.parametrize(
    "launch, spec, patch",
    [
        pytest.param(
            kda_chunk_fused.launch_packed,
            KdaChunkFusedSpec(),
            (kda_chunk_fused, "upload_chunked"),
            id="fused-launch_packed",
        ),
        pytest.param(
            kda_chunk_split.launch_packed,
            _split_spec(),
            (kda_chunk_split.prep_mod, "alloc_tiles"),
            id="split-launch_packed",
        ),
    ],
)
def test_packed_launch_refuses_at_and_admits_below_the_i32_boundary(
    monkeypatch, launch, spec, patch
):
    assert spec.head_k == spec.head_v == 128
    with pytest.raises(ValueError, match="i32"):
        launch(spec, *_dense(_OVER, _H, _T, spec.head_k, spec.head_v))
    monkeypatch.setattr(*patch, _reach)
    with pytest.raises(_Reached):
        launch(spec, *_dense(_FITS, _H, _T, spec.head_k, spec.head_v))


def test_raw_launch_refuses_at_and_admits_below_the_i32_boundary(monkeypatch):
    spec, _ = kda_chunk_split.aligned_split_specs(1)
    with pytest.raises(ValueError, match="i32"):
        kda_chunk_split.launch_raw(spec, **_raw(spec, _OVER, _T, _H))
    monkeypatch.setattr(kda_chunk_split, "upload_raw", _reach)
    with pytest.raises(_Reached):
        kda_chunk_split.launch_raw(spec, **_raw(spec, _FITS, _T, _H))


@pytest.mark.parametrize(
    "launch, spec",
    [
        (kda_chunk_fused.launch_packed, KdaChunkFusedSpec()),
        (kda_chunk_split.launch_packed, _split_spec()),
    ],
    ids=["fused", "split"],
)
@pytest.mark.parametrize(
    "field, bad",
    [
        ("q", (1, 2, 64, 64)),  # head_k disagrees with the spec
        ("v", (1, 2, 64, 64)),  # head_v disagrees with the spec
        ("g", np.uint16),  # fp32 gate passed as bf16 bits
        ("beta", (1, 2, 32)),
    ],
)
def test_packed_launch_checks_tensors_against_the_spec(launch, spec, field, bad):
    q, k, v, g, beta = _dense(1, 2, 64, spec.head_k, spec.head_v)
    got = dict(q=q, k=k, v=v, g=g, beta=beta)
    old = got[field]
    got[field] = (
        _stub(bad, old.dtype) if isinstance(bad, tuple) else _stub(old.shape, bad)
    )
    with pytest.raises(ValueError, match=field):
        launch(spec, **got)


@pytest.mark.parametrize("field", ["q", "v", "g", "dt_bias"])
def test_raw_launch_checks_tensors_against_the_spec(field):
    spec, _ = kda_chunk_split.aligned_split_specs(1)
    got = _raw(spec, 1, 64, 2)
    old = got[field]
    got[field] = _stub(old.shape[:-1] + (old.shape[-1] // 2,), old.dtype)
    with pytest.raises(ValueError, match=field):
        kda_chunk_split.launch_raw(spec, **got)


def test_launches_refuse_a_ragged_sequence():
    """T % C != 0 would silently drop the tail chunk and leave o zero-filled."""
    spec = KdaChunkFusedSpec()
    with pytest.raises(ValueError, match="not a multiple of chunk"):
        kda_chunk_fused.launch_packed(spec, *_dense(1, 2, 48, spec.head_k, spec.head_v))
    scan, _ = kda_chunk_split.aligned_split_specs(1)
    with pytest.raises(ValueError, match="not a multiple of chunk"):
        kda_chunk_split.launch_raw(scan, **_raw(scan, 1, 48, 2))
    with pytest.raises(ValueError, match="not a multiple of chunk"):
        kda_chunk_split.run_raw_split(scan, *([None] * 10), batch=1, heads=2, tseq=48)


def test_device_launches_refuse_an_array_smaller_than_the_spec():
    spec = KdaChunkFusedSpec()
    c, dk = spec.tile.chunk, spec.head_k
    with pytest.raises(ValueError, match="q holds"):
        kda_chunk_fused.run_fused(
            spec, _stub((1, c * dk // 2)), *([None] * 6), 1.0, bh=1, nc=1
        )
    scan = _split_spec()
    with pytest.raises(ValueError, match="v holds"):
        kda_chunk_split.run_scan(
            scan, None, _stub((1, c * scan.head_v // 2)), None, None, bh=1, nc=1
        )


def _dev_stub(shape, dtype, itemsize):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=dtype,
        nbytes=int(np.prod(shape, dtype=np.int64)) * itemsize,
    )


def test_direct_device_launches_refuse_wrong_dtype():
    """Same-numel bf16 DeviceArrays for f32 operands (g, beta, ht) have half the
    required bytes; direct run_prep/run_fused/run_scan must reject wrong dtypes."""
    fused = KdaChunkFusedSpec()
    c, dk, dv = fused.tile.chunk, fused.head_k, fused.head_v
    with pytest.raises(ValueError, match="g dtype"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            _dev_stub((1, c * dk), "bf16", 2),
            *([None] * 4),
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
            *([None] * 3),
            1.0,
            bh=1,
            nc=1,
        )
    with pytest.raises(ValueError, match="ht dtype"):
        kda_chunk_fused.run_fused(
            fused, *([None] * 6), _dev_stub((1, dv * dk), "bf16", 2), 1.0, bh=1, nc=1
        )
    with pytest.raises(ValueError, match="bytes"):
        kda_chunk_fused.run_fused(
            fused,
            None,
            None,
            _dev_stub((1, c * dk), "fp32", 2),
            *([None] * 4),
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
    scan = _split_spec()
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


def test_direct_raw_run_prep_refuses_wrong_dtype_and_short_buffers():
    """Direct raw run_prep validates q/k (with kv_group), g, beta, a_log, dt_bias."""
    raw = KdaChunkPrepSpec(raw_inputs=True, kv_group=2)
    B, H, T, DK = 1, 4, raw.tile.chunk, raw.head_k
    NC = T // raw.tile.chunk
    HK = H // raw.kv_group
    ok_q = _dev_stub((B, T, HK, DK), "bf16", 2)
    ok_k = _dev_stub((B, T, HK, DK), "bf16", 2)
    # short q (too few elements for HK heads)
    with pytest.raises(ValueError, match="q holds"):
        kda_chunk_prep.run_prep(
            raw,
            _dev_stub((B, T, HK, DK // 2), "bf16", 2),
            ok_k,
            None,
            None,
            None,
            1.0,
            batch=B,
            heads=H,
            tseq=T,
            nc=NC,
        )
    # wrong-dtype beta (bf16 instead of fp32)
    with pytest.raises(ValueError, match="beta dtype"):
        kda_chunk_prep.run_prep(
            raw,
            ok_q,
            ok_k,
            None,
            _dev_stub((B, T, H), "bf16", 2),
            None,
            1.0,
            batch=B,
            heads=H,
            tseq=T,
            nc=NC,
        )
    # wrong-dtype a_log (bf16 instead of fp32)
    with pytest.raises(ValueError, match="a_log dtype"):
        kda_chunk_prep.run_prep(
            raw,
            ok_q,
            ok_k,
            None,
            None,
            None,
            1.0,
            batch=B,
            heads=H,
            tseq=T,
            nc=NC,
            a_log=_dev_stub((H,), "bf16", 2),
        )
    # short dt_bias
    with pytest.raises(ValueError, match="dt_bias holds"):
        kda_chunk_prep.run_prep(
            raw,
            ok_q,
            ok_k,
            None,
            None,
            None,
            1.0,
            batch=B,
            heads=H,
            tseq=T,
            nc=NC,
            dt_bias=_dev_stub((H,), "fp32", 4),
        )


def test_gdn_prefill_and_span_refuse_non_divisible_kv_group():
    """Hv=5, Hk=2, kv_group=2 would index key-head 4//2=2 past Hk=2."""
    from builders.gfx950.kda import gdn_prefill
    from kernels.common.kda_i32_span import check_i32_index_span

    with pytest.raises(ValueError, match="not a multiple of kv_group"):
        check_i32_index_span(
            batch=1, heads=5, tseq=32, chunk=32, head_k=128, head_v=128, kv_group=2
        )
    scan, prep = gdn_prefill.gdn_specs(128, 128, 2, False)
    B, T, Hk, Hv, DK, DV = 1, scan.tile.chunk, 2, 5, scan.head_k, scan.head_v
    with pytest.raises(ValueError, match="multiple of Hk"):
        gdn_prefill.GdnPrefillLaunch(
            scan,
            prep,
            _stub((B, T, Hk, DK), np.uint16),
            _stub((B, T, Hk, DK), np.uint16),
            _stub((B, T, Hv, DV), np.uint16),
            _stub((B, T, Hv), np.float32),
            _stub((B, T, Hv), np.float32),
            _stub((Hv,), np.float32),
            _stub((Hv,), np.float32),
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
    scan = _split_spec()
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
    spec = _split_spec()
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


@pytest.mark.parametrize("dense", [False, True])
def test_check_device_numel_refuses_a_non_dense_tensor(dense):
    """Not only tiles: any device array the kernel addresses densely is refused
    when its shape and byte count look right but its memory is not dense."""
    q = SimpleNamespace(
        shape=(2, 4),
        dtype="bf16",
        nbytes=16,
        is_contiguous=lambda: dense,
    )
    if dense:
        check_device_numel(q=(q, 8, "bf16"))
        return
    with pytest.raises(
        ValueError,
        match=refusal_pattern("q must be contiguous; the kernel addresses it densely"),
    ):
        check_device_numel(q=(q, 8, "bf16"))
