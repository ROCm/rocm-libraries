# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the gfx950 bf16 MLA decode main kernel (route split).

Torch-free: the kernel is compiled to an HSACO and launched through the rocke
runtime, the reference is numpy fp32. The KV pool holds the rows of every batch
in a random order, so ``kv_indices`` is a random gather (page size 1).

Per case the kernel is checked against a per-split reference computed on the
exact token ranges :func:`kernels.mla._mla_decode_common.split_ranges` gives:

* ``S == 1`` (direct): ``out`` (bf16) and ``lse`` against the whole-row softmax;
  a row of length 0 must give ``out == 0`` and ``lse == -inf``.
* ``S > 1``: ``part_o`` (normalized fp32) and ``part_lse`` of every split; an
  empty split must write ``part_lse == -inf``.

Bars: the gate bars (``out`` / ``part_o`` ``max_abs / peak(|ref|) <= 1e-2``, ``lse``
``max_abs <= 1e-3``) and, asserted separately, tight bars tied to the measured error of
these cases (see ``OUT_TOL_*``): a regression that doubles the error fails the tight bar long
before the gate one. The layouts under test include the ones ``mla_decode_plan`` ships
(lazy threshold, bf16 partials), taken from the plan itself, and the lane has planted-bug
negative controls (a perturbed scale, a dropped last token) that must fail. Run:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_mla_decode_gfx950_numeric.py
"""

from __future__ import annotations

import ctypes
import math
import struct

import numpy as np
import pytest
from rocke.tests.gpu import probe_device_arch

requires_gfx950_gpu = pytest.mark.skipif(
    probe_device_arch()[0] != "gfx950", reason="needs a gfx950 GPU"
)

QK = 576
DV = 512
GATE_OUT_TOL = 1e-2
GATE_LSE_TOL = 1e-3
LOG2E = 1.4426950408889634
# Tight bars, tied to the worst error measured over this file (K950_ERR_REPORT=1 prints every
# case): out err / peak 4.9e-3 with fp32 partials or a direct output (300 rows of 1-100 tokens,
# where the peak of the output is small), 6.9e-3 with bf16 partials (two rows split 34 ways into
# splits of about 120 tokens); lse 4.8e-6. The bars are 1.2-1.3x over those (4x for lse).
OUT_TOL_F32 = 6e-3
OUT_TOL_BF16_PARTIAL = 8.5e-3
LSE_TOL = 2e-5
# (H, heads per wave, waves): H=64 HPW 16, H=128 HPW 32 (one head group), H=128 HPW 16 (two
# head groups), H=128 HPW 16 with 8 waves (one head group).
VARIANTS = {
    "h64": (64, 16, 4),
    "h128_hpw32": (128, 32, 4),
    "h128_hpw16": (128, 16, 4),
    "h128_w8": (128, 16, 8),
}


def _bf16_round(a: np.ndarray) -> np.ndarray:
    """fp32 values rounded to bf16 (RNE), returned as fp32."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = u + 0x7FFF + ((u >> 16) & 1)
    return (r & 0xFFFF0000).astype(np.uint32).view(np.float32)


def _bf16_bits(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def reference(q, kv, indptr, indices, scale, ranges):
    """Per batch, per split ``(o [H, 512] normalized fp32, lse [H])``; ``None`` for an
    empty range."""
    out = []
    for b, rngs in enumerate(ranges):
        rows = kv[indices[indptr[b] : indptr[b + 1]]]
        per = []
        for t0, t1 in rngs:
            if t0 >= t1:
                per.append(None)
                continue
            k = rows[t0:t1]
            s = (q[b] @ k.T).astype(np.float64) * scale
            m = s.max(axis=1, keepdims=True)
            e = np.exp(s - m)
            l = e.sum(axis=1, keepdims=True)
            o = (e @ k[:, :DV].astype(np.float64)) / l
            per.append((o.astype(np.float32), (m + np.log(l))[:, 0].astype(np.float32)))
        out.append(per)
    return out


def make_inputs(H: int, lens, seed: int):
    rng = np.random.default_rng(seed)
    B = len(lens)
    total = int(sum(lens))
    q = _bf16_round(rng.standard_normal((B, H, QK), dtype=np.float32))
    # a few rows with larger norm so the running max moves mid-sequence
    kv = _bf16_round(rng.standard_normal((max(total, 1), QK), dtype=np.float32))
    if total:
        spikes = rng.integers(0, total, size=max(1, total // 64))
        kv[spikes] *= 3.0
        kv = _bf16_round(kv)
    perm = rng.permutation(max(total, 1)).astype(np.int32)[:total]
    # pool row of the i-th token of the concatenated sequences: kv_indices = perm
    # holds the pool row of each token, so permute the pool to keep `kv` the pool.
    indptr = np.zeros(B + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(lens)
    return q, kv, indptr, perm


class _Device:
    def __init__(self):
        from rocke.runtime.hip_module import Runtime

        self.rt = Runtime()
        self.bufs: list = []

    def upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        n = max(1, int(arr.nbytes))
        dev = self.rt.alloc(n)
        host = (ctypes.c_uint8 * n).from_buffer_copy(
            arr.tobytes() if arr.nbytes else b"\0"
        )
        self.rt.memcpy_h2d(dev, host, n)
        self.bufs.append(dev)
        return dev

    def download(self, dev: int, like: np.ndarray) -> np.ndarray:
        n = int(like.nbytes)
        raw = (ctypes.c_uint8 * n)()
        self.rt.memcpy_d2h(raw, dev, n)
        return np.frombuffer(bytes(raw), dtype=like.dtype).reshape(like.shape).copy()

    def close(self):
        for d in self.bufs:
            self.rt.free(d)
        self.bufs.clear()


def run_kernel(spec, q, kv, indptr, indices, S, *, scale, row_stride=QK):
    """Compile ``spec`` and run it for ``(q, kv, indptr, indices)`` with ``S`` splits;
    returns ``(out, lse, part_o, part_lse)`` as host arrays."""
    from kernels.mla._mla_decode_common import decode_block, decode_grid
    from kernels.mla.mla_decode_gfx950 import build_mla_decode_fwd_gfx950
    from rocke.helpers.compile import compile_kernel

    B, H = q.shape[0], q.shape[1]
    art = compile_kernel(build_mla_decode_fwd_gfx950(spec), arch="gfx950")
    dev = _Device()
    try:
        fn = dev.rt.load_module(bytes(art.hsaco)).get_function(art.kernel_name)
        out0 = np.full((B, H, DV), 0xFFFF, dtype=np.uint16)  # NaN-seeded bf16
        lse0 = np.full((B, H), np.nan, dtype=np.float32)
        slots = B * S if S > 1 else 1
        bf16_part = spec.partial_dtype == "bf16"
        po0 = (
            np.full((slots, H, DV), 0xFFFF, dtype=np.uint16)  # NaN in bf16
            if bf16_part
            else np.full((slots, H, DV), np.nan, dtype=np.float32)
        )
        pl0 = np.full((slots, H), np.nan, dtype=np.float32)
        d_q = dev.upload(_bf16_bits(q))
        kv_rows = np.zeros((kv.shape[0], row_stride), dtype=np.float32)
        kv_rows[:, :QK] = (
            kv  # the pad columns hold zeros the kernel must never read as data
        )
        d_kv = dev.upload(_bf16_bits(kv_rows))
        d_ip = dev.upload(indptr)
        d_ix = dev.upload(indices if indices.size else np.zeros(1, np.int32))
        d_out = dev.upload(out0)
        d_lse = dev.upload(lse0)
        d_po = dev.upload(po0)
        d_pl = dev.upload(pl0)
        packed = struct.pack(
            "<" + "Q" * 8 + "f" + "iii",
            d_q,
            d_kv,
            d_ip,
            d_ix,
            d_out,
            d_lse,
            d_po,
            d_pl,
            float(scale),
            row_stride,
            B,
            S,
        )
        assert len(packed) == 80
        dev.rt.launch(fn, decode_grid(spec, B, S), decode_block(spec), packed)
        dev.rt.sync()
        return (
            _from_bf16_bits(dev.download(d_out, out0)),
            dev.download(d_lse, lse0),
            (
                _from_bf16_bits(dev.download(d_po, po0))
                if bf16_part
                else dev.download(d_po, po0)
            ),
            dev.download(d_pl, pl0),
        )
    finally:
        dev.close()


def _drop_last_token(lens, indptr, indices):
    """The inputs of a planted bug: the kernel is given every row one token shorter."""
    keep, new_lens = [], []
    for b, n in enumerate(lens):
        n_k = max(n - 1, 0)
        keep.append(indices[indptr[b] : indptr[b] + n_k])
        new_lens.append(n_k)
    ip = np.zeros(len(lens) + 1, dtype=np.int32)
    ip[1:] = np.cumsum(new_lens)
    return new_lens, ip, np.concatenate(keep) if keep else indices[:0]


def check_spec(
    spec,
    lens,
    S: int,
    *,
    seed: int = 0,
    row_stride: int = QK,
    kernel_scale_factor: float = 1.0,
    drop_last_token: bool = False,
    scale_mul: float = 1.0,
    lse_tol: float = LSE_TOL,
    tag0: str = "",
):
    """Run ``spec`` on ``lens`` with ``S`` splits against the per-split fp64 reference
    (``scale_mul`` sharpens the softmax: the scores scale by it, and the lse grows with it, so its
    absolute error does too: ``lse_tol``). The two keyword arguments plant a bug in what the KERNEL
    is given (not in the reference), for the negative controls."""
    import os

    from kernels.mla._mla_decode_common import split_ranges

    H = spec.num_heads
    scale = scale_mul / math.sqrt(QK)
    q, kv, indptr, indices = make_inputs(H, lens, seed)
    ranges = split_ranges(list(lens), S, spec.bn())
    ref = reference(q, kv, indptr, indices, scale, ranges)
    k_lens, k_indptr, k_indices = (
        _drop_last_token(lens, indptr, indices)
        if drop_last_token
        else (list(lens), indptr, indices)
    )
    out, lse, part_o, part_lse = run_kernel(
        spec,
        q,
        kv,
        k_indptr,
        k_indices,
        S,
        scale=scale * kernel_scale_factor,
        row_stride=row_stride,
    )
    out_tol = (
        OUT_TOL_BF16_PARTIAL if S > 1 and spec.partial_dtype == "bf16" else OUT_TOL_F32
    )
    kind = "bf16_partial" if out_tol == OUT_TOL_BF16_PARTIAL else "f32"
    for b, per in enumerate(ref):
        for s_, r in enumerate(per):
            tag = (
                f"{tag0} {spec.kernel_name()} lens={list(lens)} S={S} b={b} split={s_}"
            )
            if S == 1:
                got_o, got_l = out[b], lse[b]
            else:
                got_o, got_l = part_o[b * S + s_], part_lse[b * S + s_]
            if r is None:
                assert np.all(np.isneginf(got_l)), f"{tag}: empty range lse {got_l[:4]}"
                if S == 1:
                    assert np.all(got_o == 0.0), f"{tag}: empty direct out != 0"
                continue
            ref_o, ref_l = r
            assert np.all(np.isfinite(got_o)), f"{tag}: non-finite O"
            peak = float(np.abs(ref_o).max())
            rel = float(np.abs(got_o - ref_o).max()) / peak
            lerr = float(np.abs(got_l - ref_l).max())
            if os.environ.get("K950_ERR_REPORT"):
                print(f"ERRSTAT {kind} {rel:.3e} lse {lerr:.2e} {tag}")
            # gate bars, then the tight ones tied to the measured error
            assert rel <= GATE_OUT_TOL, f"{tag}: gate: O err/peak {rel:.3e}"
            assert lerr <= GATE_LSE_TOL, f"{tag}: gate: lse err {lerr:.3e}"
            assert rel <= out_tol, f"{tag}: O err/peak {rel:.3e} > {out_tol:.1e}"
            assert lerr <= lse_tol, f"{tag}: lse err {lerr:.3e} > {lse_tol:.1e}"


def check_case(
    variant: str,
    lens,
    S: int,
    *,
    seed: int = 0,
    slots: int = 0,
    row_stride: int = QK,
    partial_dtype: str = "f32",
):
    from kernels.mla._mla_decode_common import MlaDecodeSpec

    H, hpw, waves = VARIANTS[variant]
    spec = MlaDecodeSpec(
        "gfx950",
        H,
        heads_per_wave=hpw,
        waves=waves,
        kv_slots=slots,
        partial_dtype=partial_dtype,
    )
    check_spec(spec, lens, S, seed=seed, row_stride=row_stride, tag0=variant)


def planned(H: int, lens, num_splits=None):
    """The launch ``mla_decode_plan`` ships for ``lens``: its spec (layout, lazy threshold,
    partial dtype), split count and grid."""
    from dispatch.mla.decode import mla_decode_plan
    from kernels.mla._mla_decode_common import decode_block, decode_grid

    plan = mla_decode_plan(
        "gfx950", H, len(lens), max(lens), 256, num_splits=num_splits
    )
    assert plan.main_grid == decode_grid(plan.spec, len(lens), plan.num_splits)
    assert plan.main_block == decode_block(plan.spec)
    return plan


# (lens, S) cases; BN = 32
_DIRECT = [
    ([512], 1),
    ([512, 512, 512], 1),
    ([1, 31, 33, 97, 32, 64, 65], 1),  # ragged: 1, BN-1, BN+1, a prime, exact tiles
    ([0, 40, 0, 7], 1),  # empty rows next to short ones
]
_PARTIAL = [
    ([512], 4),
    ([1, 31, 33, 97, 32, 64, 65], 4),
    (
        [40, 0, 100],
        4,
    ),  # empty splits (len 40: chunk 32 -> splits 2, 3 empty), empty row
    ([300, 129], 8),
]


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("lens,S", _DIRECT + _PARTIAL, ids=lambda v: str(v))
def test_decode_matches_reference(variant, lens, S):
    check_case(variant, lens, S)


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize(
    "lens,S", _PARTIAL + [([8192], 8), ([97, 4099], 7)], ids=lambda v: str(v)
)
def test_decode_bf16_partials(variant, lens, S):
    """bf16 ``part_o`` (``O / l`` rounded to nearest even): each slot against the fp64
    reference within the gate bar, empty splits still ``part_lse == -inf``."""
    check_case(variant, lens, S, seed=7, partial_dtype="bf16")


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize(
    "lens,S", [([8192, 8192], 1), ([8192], 8)], ids=lambda v: str(v)
)
def test_decode_long_context(variant, lens, S):
    check_case(variant, lens, S, seed=1)


@requires_gfx950_gpu
@pytest.mark.gpu
def test_decode_padded_kv_rows():
    """``kv_row_stride`` larger than 576: the rows are addressed by the stride."""
    check_case("h64", [97, 200], 2, seed=4, row_stride=640)


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["h64", "h128_hpw32"])
def test_decode_more_batches_than_compute_units(variant):
    check_case(variant, [40, 7, 64] * 100, 1, seed=5)
    check_case(variant, [33] * 300, 3, seed=6)


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("slots", [3, 4])
def test_decode_ring_depths(slots):
    check_case("h64", [200, 97], 2, seed=2, slots=slots)


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "heads,hpw,waves,tau",
    [
        (64, 16, 4, 8.0),
        (64, 16, 4, 16.0),
        (64, 16, 4, 32.0),
        (128, 16, 8, 32.0),
        (128, 16, 4, 32.0),
    ],
)
def test_decode_lazy_rescale_threshold(heads, hpw, waves, tau):
    """A lazy threshold keeps the running max stale, which must not change the result."""
    from kernels.mla._mla_decode_common import MlaDecodeSpec

    spec = MlaDecodeSpec("gfx950", heads, heads_per_wave=hpw, waves=waves, lazy_tau=tau)
    check_spec(spec, [400], 1, seed=3, tag0=f"tau{tau:g}")


def rescales_after_the_first_tile(H, lens, seed, scale, tau, bn):
    """How many (batch row, head, tile) triples take the rescale branch after tile 0: the tile's
    max exceeds the stale running max by more than ``tau`` (log2 domain). The numpy twin of the
    kernel's rule, on the inputs ``check_spec`` generates."""
    q, kv, indptr, indices = make_inputs(H, lens, seed)
    taken = 0
    for b, n in enumerate(lens):
        rows = kv[indices[indptr[b] : indptr[b + 1]]]
        s = (q[b] @ rows.T).astype(np.float64) * scale * LOG2E
        m = s[:, :bn].max(axis=1)
        for t0 in range(bn, n, bn):
            tile_max = s[:, t0 : t0 + bn].max(axis=1)
            take = tile_max > m + tau
            taken += int(take.sum())
            m = np.where(take, tile_max, m)
    return taken


# Absolute lse error bar of the sharp inputs: the lse is about 14 to 30 times larger there, with the
# fp32 spacing of its values (measured worst 7.6e-5).
PEAKY_LSE_TOL = 2e-4
# (heads, scale multiplier): the shipped threshold of each head count (``ARCH_LAZY_TAU``) with a
# softmax sharp enough that the max moves by more than tau after the first tile, so the taken
# rescale path (stale max, then a jump) runs on the shipped spec.
_PEAKY = [(64, 14.0), (128, 30.0)]


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,scale_mul", _PEAKY, ids=["h64_tau16", "h128_tau32"])
@pytest.mark.parametrize("S", [1, 4])
@pytest.mark.parametrize("partial_dtype", ["f32", "bf16"])
def test_peaky_softmax_takes_the_rescale_path_of_the_shipped_threshold(
    H, scale_mul, S, partial_dtype
):
    import dataclasses

    from dispatch.mla.decode import default_decode_spec

    spec = dataclasses.replace(
        default_decode_spec("gfx950", H), partial_dtype=partial_dtype
    )
    lens = [2048, 777]
    scale = scale_mul / math.sqrt(QK)
    assert spec.lazy_tau > 0
    assert (
        rescales_after_the_first_tile(H, lens, 3, scale, spec.lazy_tau, spec.bn()) > 0
    )
    check_spec(
        spec,
        lens,
        S,
        seed=3,
        scale_mul=scale_mul,
        lse_tol=PEAKY_LSE_TOL,
        tag0=f"peaky{scale_mul:g}",
    )


@requires_gfx950_gpu
@pytest.mark.gpu
def test_peaky_softmax_planted_bug_fails_the_bars():
    """Negative control of the lazy-rescale lane: a scale 2% off must not pass on the sharp inputs."""
    from dispatch.mla.decode import default_decode_spec

    spec = default_decode_spec("gfx950", 64)
    with pytest.raises(AssertionError):
        check_spec(
            spec,
            [2048, 777],
            1,
            seed=3,
            scale_mul=14.0,
            kernel_scale_factor=1.02,
            tag0="PLANTED",
        )


# ---------------------------------------------------------------------------
# The launches the plan ships, planted-bug controls, repeat launches
# ---------------------------------------------------------------------------

# (H, lens, forced S or None, expected waves): the plan's own spec and split count.
_PLANNED = [
    (64, [8192, 8192], None, 4),  # many splits, bf16 partials, lazy threshold 16
    (64, [(7 * i) % 97 + 1 for i in range(300)], None, 4),  # more rows than CUs: direct
    (64, [2049, 33, 700, 1, 513], None, 4),  # ragged
    (128, [900, 300], None, 4),  # narrow layout: two 16-head groups
    (128, [1024] * 40, None, 8),  # wide layout: 8 waves, one head group
    (128, [8192], 8, 4),  # one row, forced S: the narrow layout
]


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,lens,S,waves", _PLANNED, ids=lambda v: str(v)[:24])
def test_planned_launch_matches_reference(H, lens, S, waves):
    plan = planned(H, lens, S)
    assert plan.spec.waves == waves
    if plan.num_splits > 1:
        assert plan.spec.partial_dtype == "bf16"
    check_spec(plan.spec, lens, plan.num_splits, seed=H, tag0="plan")


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "bug",
    [
        {"kernel_scale_factor": 1.02},  # scores 2% too large
        {"drop_last_token": True},  # a mask / range off-by-one
    ],
    ids=["scale", "dropped_token"],
)
def test_planted_bug_fails_the_bars(bug):
    """Negative control: the bars must reject a wrong kernel, not only pass a right one."""
    plan = planned(64, [2048, 4099])
    with pytest.raises(AssertionError):
        check_spec(
            plan.spec, [2048, 4099], plan.num_splits, seed=9, tag0="PLANTED", **bug
        )
    # the same call without the bug passes (the failure above is the bug's)
    check_spec(plan.spec, [2048, 4099], plan.num_splits, seed=9)


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "H,lens,S,waves",
    [_PLANNED[0], _PLANNED[3], _PLANNED[4], _PLANNED[1]],
    ids=["h64", "h128_narrow", "h128_wide", "direct"],
)
def test_repeated_launches_are_bitwise_identical(H, lens, S, waves):
    """Race / stale-state guard for the inline-asm DMA pipeline: the same launch several times,
    each into freshly allocated NaN-seeded buffers (other addresses, other LDS and register
    history between launches), must give identical bits. An unsynchronised DMA or id-ring read
    shows up as a difference, or as a wrong value in the check above."""
    plan = planned(H, lens, S)
    q, kv, indptr, indices = make_inputs(H, lens, 11)
    scale = 1.0 / math.sqrt(QK)
    runs = [
        run_kernel(plan.spec, q, kv, indptr, indices, plan.num_splits, scale=scale)
        for _ in range(6)
    ]
    for r in runs[1:]:
        for a, b in zip(runs[0], r):
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
