# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the gfx942 bf16 MLA decode main kernel (route split).

Torch-free: a numpy fp64 reference over bf16-rounded inputs, the kernel compiled
and launched through :mod:`rocke.runtime`. Direct launches (``S == 1``) are
compared with the final ``out`` / ``lse``; split launches (``S > 1``) are
compared slot by slot with the per-split normalised partials
(``part_o`` / ``part_lse``), empty splits with ``part_lse == -inf``.

Bars: the gate bars (``max|out - ref| / max|ref| <= 1e-2``, ``|lse - ref| <= 1e-3``) and,
asserted separately, tight bars tied to the measured error of these cases (``OUT_TOL_*``,
``LSE_TOL``): a regression that doubles the error fails the tight bar long before the gate
one. The lane also launches the layouts ``mla_decode_plan`` ships (lazy threshold, bf16
partials, taken from the plan), has planted-bug negative controls (a perturbed scale, a
dropped last token) that must fail, and a bitwise repeat-launch test.
"""

from __future__ import annotations

import functools
import struct
from dataclasses import dataclass

import numpy as np
import pytest

from rocke.tests.gpu import probe_device_arch

requires_gfx942_gpu = pytest.mark.skipif(
    probe_device_arch()[0] != "gfx942", reason="needs a gfx942 GPU"
)

ERR_BAR = 1e-2  # gate bars
LSE_BAR = 1e-3
# Tight bars, tied to the worst error measured over this file (K942_ERR_REPORT=1 prints every
# case): out err / peak 6.2e-3 with fp32 partials or a direct output (400 rows of 1-100 tokens,
# where the peak of the output is small), 6.5e-3 with bf16 partials; lse 1.04e-4 (the 32-heads-
# per-wave layout, direct, 2048 tokens; 4e-6 elsewhere). The bars are 1.3x over those.
OUT_TOL_F32 = 8e-3
OUT_TOL_BF16_PARTIAL = 8.5e-3
LSE_TOL = 1.5e-4
QK = 576
V = 512


@dataclass
class Problem:
    q: np.ndarray  # [B, H, 576] f32 (bf16-exact)
    kv: np.ndarray  # [rows, stride] f32 (bf16-exact); columns >= 576 are padding
    indptr: np.ndarray  # [B + 1] i32
    indices: np.ndarray  # [total] i32, random token order
    lens: list[int]
    sm_scale: float


def make_problem(
    B: int,
    H: int,
    lens: list[int],
    *,
    seed: int = 0,
    row_stride: int = QK,
    scale_mul: float = 1.0,
) -> Problem:
    """Random bf16-exact inputs; rows of every batch are drawn without repeats in a
    random order from one shared pool, with some spare rows."""
    from rocke.numeric import storage

    rng = np.random.default_rng(seed)
    total = int(sum(lens))
    rows = total + 5
    q = storage.decode(storage.encode(rng.standard_normal((B, H, QK)), "bf16"), "bf16")
    kv = rng.standard_normal((rows, row_stride)).astype(np.float32)
    # A few rows with a large norm so the softmax is not flat.
    kv[:, :QK] *= np.exp(rng.standard_normal((rows, 1)) * 0.5).astype(np.float32)
    kv[:, QK:] = 1e4  # padding columns: a kernel that reads them fails loudly
    kv = storage.decode(storage.encode(kv, "bf16"), "bf16")
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    indices = rng.permutation(rows)[:total].astype(np.int32)
    return Problem(q, kv, indptr, indices, list(lens), scale_mul / np.sqrt(QK))


def reference_range(p: Problem, b: int, t0: int, t1: int):
    """``(O [H, 512], lse [H])`` of batch ``b`` over tokens ``[t0, t1)`` in fp64."""
    rows = p.indices[p.indptr[b] + t0 : p.indptr[b] + t1]
    k = p.kv[rows, :QK].astype(np.float64)
    s = p.q[b].astype(np.float64) @ k.T * p.sm_scale
    m = s.max(axis=1, keepdims=True)
    e = np.exp(s - m)
    den = e.sum(axis=1, keepdims=True)
    return (e @ k[:, :V]) / den, (m + np.log(den))[:, 0]


def split_ranges(lens: list[int], S: int, bn: int = 16):
    from kernels.mla._mla_decode_common import split_ranges as sr

    return sr(lens, S, bn)


def _u8(a: np.ndarray):
    import ctypes

    a = np.ascontiguousarray(a)
    return (ctypes.c_uint8 * max(1, a.nbytes)).from_buffer_copy(
        a.tobytes() if a.nbytes else b"\0"
    )


@functools.lru_cache(maxsize=None)
def compile_spec(spec):
    """``(runtime, function)`` of the kernel built for ``spec``."""
    from kernels.mla.mla_decode_gfx942 import build_mla_decode_fwd_gfx942
    from rocke.helpers import compile_kernel
    from rocke.runtime.hip_module import Runtime

    art = compile_kernel(build_mla_decode_fwd_gfx942(spec), arch="gfx942")
    rt = Runtime()
    return rt, rt.load_module(art.hsaco).get_function(art.kernel_name)


class Device:
    """Device buffers of one problem; ``launch`` runs the kernel once."""

    def __init__(self, spec, p: Problem, S: int):
        from kernels.mla._mla_decode_common import num_partial_slots
        from kernels.mla._mla_decode_common import decode_block, decode_grid
        from rocke.numeric import storage

        self.spec, self.p, self.S = spec, p, S
        self.rt, self.fn = compile_spec(spec)
        B, H = p.q.shape[0], p.q.shape[1]
        self.B, self.H = B, H
        slots = max(1, num_partial_slots(spec, B, S))
        self.slots = slots
        # NaN patterns: 0xFF bytes are NaN in both bf16 and f32.
        part_o = (
            np.full((slots, H, V), 0xFFFF, np.uint16)
            if spec.partial_dtype == "bf16"
            else np.full((slots, H, V), np.nan, np.float32)
        )
        host = {
            "q": storage.encode(p.q, "bf16"),
            "kv": storage.encode(p.kv, "bf16"),
            "indptr": p.indptr,
            "indices": p.indices if len(p.indices) else np.zeros(1, np.int32),
            "out": np.full((B, H, V), 0xFFFF, np.uint16),
            "lse": np.full((B, H), np.nan, np.float32),
            "part_o": part_o,
            "part_lse": np.full((slots, H), np.nan, np.float32),
        }
        self.host = host
        self.dev = {}
        for k, a in host.items():
            ptr = self.rt.alloc(max(1, a.nbytes))
            self.rt.memcpy_h2d(ptr, _u8(a), a.nbytes)
            self.dev[k] = ptr
        d = self.dev
        self.args = struct.pack(
            "<" + "Q" * 8 + "f" + "iii",
            d["q"], d["kv"], d["indptr"], d["indices"], d["out"], d["lse"],
            d["part_o"], d["part_lse"],
            float(p.sm_scale), int(p.kv.shape[1]), B, S,
        )  # fmt: skip
        self.grid = decode_grid(spec, B, S)
        self.block = decode_block(spec)

    def launch(self):
        self.rt.launch(self.fn, self.grid, self.block, self.args)

    def fetch(self, name):
        import ctypes

        a = self.host[name]
        raw = (ctypes.c_uint8 * a.nbytes)()
        self.rt.memcpy_d2h(raw, self.dev[name], a.nbytes)
        return np.frombuffer(bytes(raw), dtype=a.dtype).reshape(a.shape).copy()

    def free(self):
        for ptr in self.dev.values():
            self.rt.free(ptr)


def run_raw(spec, p: Problem, S: int) -> dict:
    """One launch of ``spec`` on ``p`` into fresh NaN-seeded buffers: the fetched arrays."""
    from rocke.numeric import storage

    dev = Device(spec, p, S)
    try:
        dev.launch()
        dev.rt.sync()
        res = {n: dev.fetch(n) for n in ("out", "lse", "part_o", "part_lse")}
    finally:
        dev.free()
    res["out"] = storage.decode(res["out"], "bf16")
    return res


def _kernel_problem(p: Problem, scale_factor: float, drop_last: bool) -> Problem:
    """The problem the KERNEL is given when a bug is planted (the reference keeps ``p``)."""
    import dataclasses

    if not drop_last:
        return dataclasses.replace(p, sm_scale=p.sm_scale * scale_factor)
    lens, keep = [], []
    for b, n in enumerate(p.lens):
        n_k = max(n - 1, 0)
        lens.append(n_k)
        keep.append(p.indices[p.indptr[b] : p.indptr[b] + n_k])
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    return dataclasses.replace(
        p,
        indptr=indptr,
        indices=np.concatenate(keep).astype(np.int32),
        lens=lens,
        sm_scale=p.sm_scale * scale_factor,
    )


def run_and_check(
    spec,
    p: Problem,
    S: int,
    *,
    kernel_scale_factor: float = 1.0,
    drop_last_token: bool = False,
    tag0: str = "",
) -> None:
    """Run ``spec`` on ``p`` with ``S`` splits against the per-split fp64 reference. The two
    keyword arguments plant a bug in what the KERNEL is given (not in the reference), for the
    negative controls."""
    import os

    from rocke.numeric import storage

    kp = _kernel_problem(p, kernel_scale_factor, drop_last_token)
    got = run_raw(spec, kp, S)
    out, lse, part_o, part_lse = got["out"], got["lse"], got["part_o"], got["part_lse"]
    if spec.partial_dtype == "bf16":
        part_o = storage.decode(part_o, "bf16")
    bf16_part = S > 1 and spec.partial_dtype == "bf16"
    out_tol = OUT_TOL_BF16_PARTIAL if bf16_part else OUT_TOL_F32
    kind = "bf16_partial" if bf16_part else "f32"
    ranges = split_ranges(p.lens, S)
    worst_err = worst_lse = 0.0
    for b in range(len(p.lens)):
        for s, (t0, t1) in enumerate(ranges[b]):
            tag = f"{tag0} {spec.kernel_name()} b={b} s={s} [{t0},{t1})"
            if S == 1:
                got_o, got_l = out[b], lse[b]
            else:
                got_o, got_l = part_o[b * S + s], part_lse[b * S + s]
            if t1 == t0:
                if S == 1:
                    assert np.all(got_o == 0), f"b={b}: empty direct out != 0"
                assert np.all(got_l == -np.inf), f"b={b} s={s}: empty lse not -inf"
                continue
            ref_o, ref_l = reference_range(p, b, t0, t1)
            assert np.all(np.isfinite(got_o)), f"b={b} s={s}: non-finite out"
            peak = max(float(np.abs(ref_o).max()), 1e-30)
            err = float(np.abs(got_o - ref_o).max()) / peak
            le = float(np.abs(got_l - ref_l).max())
            worst_err, worst_lse = max(worst_err, err), max(worst_lse, le)
            if os.environ.get("K942_ERR_REPORT") and "PLANTED" not in tag0:
                print(f"ERRSTAT {kind} {err:.3e} lse {le:.2e} {tag}")
            # gate bars, then the tight ones tied to the measured error
            assert err <= ERR_BAR, f"{tag}: gate: err/peak {err:.3e}"
            assert le <= LSE_BAR, f"{tag}: gate: lse err {le:.3e}"
            assert err <= out_tol, f"{tag}: err/peak {err:.3e} > {out_tol:.1e}"
            assert le <= LSE_TOL, f"{tag}: lse err {le:.3e} > {LSE_TOL:.1e}"
    print(f"  worst err/peak {worst_err:.3e}  worst lse err {worst_lse:.3e}")


def _spec(H, hpw=16, slots=2, tau=0.0, partial_dtype="f32", kv_nt=False):
    from kernels.mla._mla_decode_common import MlaDecodeSpec

    return MlaDecodeSpec(
        arch="gfx942",
        num_heads=H,
        heads_per_wave=hpw,
        kv_slots=slots,
        lazy_tau=tau,
        partial_dtype=partial_dtype,
        kv_nt=kv_nt,
    )


# (H, heads_per_wave, kv_slots)
VARIANTS = [(64, 16, 2), (64, 16, 3), (128, 16, 2), (128, 32, 2), (128, 32, 3)]

# Per-batch lengths: ragged around the tile size (16), a prime, and long contexts.
RAGGED = [1, 15, 16, 17, 97, 33, 255, 4099]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,hpw,slots", VARIANTS)
@pytest.mark.parametrize(
    "lens",
    [[512], [8192, 8192], RAGGED, [0, 40, 0, 16]],
    ids=["ctx512", "ctx8192_b2", "ragged", "empty_rows"],
)
def test_direct(H, hpw, slots, lens):
    p = make_problem(len(lens), H, lens, seed=len(lens) + H)
    run_and_check(_spec(H, hpw, slots), p, 1)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,hpw,slots", VARIANTS)
@pytest.mark.parametrize(
    "lens,S",
    [
        ([512, 512, 512], 4),
        ([8192, 8192], 8),
        (RAGGED, 4),
        ([20, 1, 0, 100], 8),  # S > tiles: empty splits, len 0, a one-token batch
        ([97, 4099], 7),
    ],
    ids=["ctx512_s4", "ctx8192_s8", "ragged_s4", "empty_splits_s8", "prime_s7"],
)
def test_partial(H, hpw, slots, lens, S):
    p = make_problem(len(lens), H, lens, seed=S + H)
    run_and_check(_spec(H, hpw, slots), p, S)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "H,hpw,slots", [(64, 16, 2), (64, 16, 3), (128, 16, 3), (128, 32, 3)]
)
@pytest.mark.parametrize(
    "lens,S",
    [
        ([8192, 8192], 8),
        (RAGGED, 4),
        ([20, 1, 0, 100], 8),  # S > tiles: empty splits, len 0, a one-token batch
        ([97, 4099], 7),
    ],
    ids=["ctx8192_s8", "ragged_s4", "empty_splits_s8", "prime_s7"],
)
def test_partial_bf16(H, hpw, slots, lens, S):
    """bf16 ``part_o`` (round to nearest even of ``O / l``): each slot against the fp64
    reference within the gate bar, empty splits still ``part_lse == -inf``."""
    p = make_problem(len(lens), H, lens, seed=S + H + 1)
    run_and_check(_spec(H, hpw, slots, 32.0, "bf16"), p, S)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("tau", [0.0, 8.0, 32.0])
@pytest.mark.parametrize("H,hpw,slots", [(64, 16, 2), (64, 16, 3), (128, 32, 3)])
@pytest.mark.parametrize("scale_mul", [6.0, 14.0], ids=["peaky", "very_peaky"])
def test_peaky_softmax_and_lazy_rescale(tau, H, hpw, slots, scale_mul):
    """Sharper scores so the running max moves late and often: a lazy threshold
    keeps a stale max up to ``tau`` (log2) below a score, so P reaches 2^tau."""
    lens = [2048, 777]
    p = make_problem(2, H, lens, seed=11, scale_mul=scale_mul)
    run_and_check(_spec(H, hpw, slots, tau), p, 1)
    run_and_check(_spec(H, hpw, slots, tau), p, 4)


@requires_gfx942_gpu
@pytest.mark.gpu
def test_padded_kv_row_stride():
    """``kv_row_stride`` past 576 (rows padded to 592 elements)."""
    p = make_problem(2, 64, [300, 129], seed=5, row_stride=592)
    run_and_check(_spec(64), p, 1)
    run_and_check(_spec(64), p, 3)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("partial_dtype", ["f32", "bf16"])
@pytest.mark.parametrize("H,hpw,slots", [(64, 16, 2), (128, 16, 3), (128, 32, 2)])
@pytest.mark.parametrize(
    "lens,S",
    [([8192, 8192], 8), ([1, 15, 17, 97, 4099], 5), ([20, 0, 100], 8), ([512], 1)],
    ids=["ctx8192_s8", "ragged_s5", "empty_s8", "direct"],
)
def test_end_to_end_through_the_merge(H, hpw, slots, lens, S, partial_dtype):
    """Main kernel + merge kernel (the shared runner) against the whole-op reference."""
    from builders.mla.mla_decode_runner import run_mla_decode
    from builders.mla.ref_mla_decode import make_decode_problem, ref_mla_decode

    prob = make_decode_problem(lens, H, seed=H + S, row_stride=592)
    args = (
        prob["q"], prob["kv"], prob["kv_indptr"], prob["kv_indices"], prob["sm_scale"],
    )  # fmt: skip
    spec = _spec(H, hpw, slots, partial_dtype=partial_dtype)
    res = run_mla_decode("gfx942", *args, spec=spec, num_splits=S)
    assert res.plan.spec.partial_dtype == partial_dtype
    ref_o, ref_l = ref_mla_decode(*args)
    peak = max(float(np.abs(ref_o).max()), 1e-30)
    assert float(np.abs(res.out - ref_o).max()) / peak <= ERR_BAR
    live = np.array(lens) > 0
    assert float(np.abs(res.lse[live] - ref_l[live]).max()) <= LSE_BAR
    assert np.all(res.out[~live] == 0) and np.all(res.lse[~live] == -np.inf)


@functools.lru_cache(maxsize=None)
def _lds_poison():
    """``(runtime, function)`` of a kernel that fills the whole 64 KiB of LDS with
    NaNs and reads it back (so the stores are not dead)."""
    from rocke.core.ir import F32, IRBuilder, PtrType
    from rocke.helpers import compile_kernel
    from rocke.runtime.hip_module import Runtime

    b = IRBuilder("mla_decode_lds_poison")
    b.kernel.attrs["max_workgroup_size"] = 256
    out = b.param("out", PtrType(F32, "global"), noalias=True, writeonly=True, align=16)
    tid = b.thread_id_x()
    buf = b.smem_alloc(F32, [16384])
    nan = b.bitcast(b.const_i32(0x7FC00000), F32)
    vec = b.vec_pack([nan, nan, nan, nan], F32)
    base = b.mul(tid, b.const_i32(4))
    for i in range(16):
        b.smem_store_vN_f32(buf, [b.add(base, b.const_i32(1024 * i))], vec, 4)
    b.sync()
    back = b.smem_load_vN_f32(buf, base, n=4)
    b.global_store(out, tid, b.vec_extract(back, 0), align=4)
    art = compile_kernel(b.kernel, arch="gfx942")
    rt = Runtime()
    return rt, rt.load_module(art.hsaco).get_function(art.kernel_name)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "H,hpw,slots", [(64, 16, 3), (128, 16, 3), (128, 32, 3), (64, 16, 2)]
)
@pytest.mark.parametrize(
    "lens,S",
    [([16], 1), ([33, 512], 2), ([4099, 97], 5)],
    ids=["one_tile", "ragged", "prime"],
)
def test_stale_lds_does_not_leak_into_the_result(H, hpw, slots, lens, S):
    """A kernel that fills every CU's LDS with NaNs runs right before each launch, five
    times; the outputs must be finite, match the reference, and be bitwise identical
    across the launches. Guards the explicit ``vmcnt`` protocol of the direct-to-LDS tile
    loads (a wait that is a no-op reads the tile the previous kernel left behind)."""
    spec = _spec(H, hpw, slots, 32.0)
    p = make_problem(len(lens), H, lens, seed=3 + S)
    dev = Device(spec, p, S)
    prt, pfn = _lds_poison()
    pout = prt.alloc(256 * 4)
    import struct as _struct

    outs = []
    try:
        for _ in range(5):
            for k in ("out", "lse", "part_o", "part_lse"):
                a = dev.host[k]
                dev.rt.memcpy_h2d(dev.dev[k], _u8(a), a.nbytes)
            prt.launch(pfn, (4 * 304, 1, 1), (256, 1, 1), _struct.pack("<Q", pout))
            prt.sync()
            dev.launch()
            dev.rt.sync()
            outs.append(
                {
                    k: dev.fetch(k).tobytes()
                    for k in ("out", "lse", "part_o", "part_lse")
                }
            )
    finally:
        prt.free(pout)
        dev.free()
    for o in outs[1:]:
        assert o == outs[0], "result differs between launches behind a poison kernel"
    run_and_check(spec, p, S)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,hpw,slots", [(64, 16, 3), (128, 16, 3), (128, 32, 3)])
@pytest.mark.parametrize("lens,S", [([4099, 97], 1), ([4099, 97], 5), ([33], 3)])
def test_kv_nt_numeric(H, hpw, slots, lens, S):
    """The non-temporal KV tile loads (the spec's own ``kv_nt``, with the kernel name it implies)."""
    spec = _spec(H, hpw, slots, 32.0, kv_nt=True)
    assert spec.kernel_name().endswith("_nt")
    p = make_problem(len(lens), H, lens, seed=S + H)
    run_and_check(spec, p, S)


# ---------------------------------------------------------------------------
# The launches the plan ships, planted-bug controls, repeat launches
# ---------------------------------------------------------------------------


def planned(H: int, lens, num_splits=None):
    """The launch ``mla_decode_plan`` ships for ``lens``: its spec (layout, lazy threshold,
    partial dtype), split count and grid."""
    from dispatch.mla.decode import mla_decode_plan
    from kernels.mla._mla_decode_common import decode_block, decode_grid

    plan = mla_decode_plan(
        "gfx942", H, len(lens), max(lens), 304, num_splits=num_splits
    )
    assert plan.main_grid == decode_grid(plan.spec, len(lens), plan.num_splits)
    assert plan.main_block == decode_block(plan.spec)
    return plan


# (H, lens, forced S or None, heads per wave, head groups): the plan's own spec and split count.
_PLANNED = [
    (64, [8192, 8192], None, 16, 1),  # many splits, bf16 partials, lazy threshold 32
    (
        64,
        [(7 * i) % 97 + 1 for i in range(400)],
        None,
        16,
        1,
    ),  # more rows than CUs: direct
    (64, [2049, 33, 700, 1, 513], None, 16, 1),  # ragged
    (128, [900, 300], None, 16, 2),  # two 16-head groups for few rows
    (
        128,
        [257 + (i % 7) for i in range(32)],
        None,
        32,
        1,
    ),  # 32 heads per wave for many rows
    (128, [8192], 8, 16, 2),  # one row, forced S
]


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("H,lens,S,hpw,groups", _PLANNED, ids=lambda v: str(v)[:24])
def test_planned_launch_matches_reference(H, lens, S, hpw, groups):
    plan = planned(H, lens, S)
    assert (plan.spec.heads_per_wave, plan.spec.head_groups()) == (hpw, groups)
    assert plan.spec.lazy_tau > 0
    if plan.num_splits > 1:
        assert plan.spec.partial_dtype == "bf16"
    p = make_problem(len(lens), H, lens, seed=H + len(lens))
    run_and_check(plan.spec, p, plan.num_splits, tag0="plan")


@requires_gfx942_gpu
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
    lens = [2048, 4099]
    plan = planned(64, lens)
    p = make_problem(len(lens), 64, lens, seed=9)
    with pytest.raises(AssertionError):
        run_and_check(plan.spec, p, plan.num_splits, tag0="PLANTED", **bug)
    # the same call without the bug passes (the failure above is the bug's)
    run_and_check(plan.spec, p, plan.num_splits)


@requires_gfx942_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    [_PLANNED[0], _PLANNED[3], _PLANNED[4], _PLANNED[1]],
    ids=["h64", "h128_narrow", "h128_wide", "direct"],
)
def test_repeated_launches_are_bitwise_identical(case):
    """Race / stale-state guard for the direct-to-LDS copy pipeline: the same launch several
    times, each into freshly allocated NaN-seeded buffers (other addresses, other LDS and
    register history between launches), must give identical bits. An unsynchronised copy shows
    up as a difference, or as a wrong value in the check above."""
    H, lens, S, _hpw, _groups = case
    plan = planned(H, lens, S)
    p = make_problem(len(lens), H, lens, seed=11)
    runs = [run_raw(plan.spec, p, plan.num_splits) for _ in range(6)]
    for r in runs[1:]:
        for name in runs[0]:
            a, b = runs[0][name], r[name]
            assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), name
