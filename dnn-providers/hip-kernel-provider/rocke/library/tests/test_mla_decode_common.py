# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests of the shared MLA decode module: spec, kernel ABI, route-split arithmetic.

The Python model (:func:`split_ranges`) is the oracle the host runner, the merge
kernel and the GPU numeric tests lean on, so these tests pin its properties on
random ragged batches. The IR twin (:func:`emit_split_work`) is checked on a
device by ``test_mla_decode_common_numeric.py``; here it is only built and lowered.
"""

from __future__ import annotations

import random

import pytest

from kernels.mla import _mla_decode_common as C
from kernels.mla._mla_decode_common import (
    MLA_DECODE_ARGS,
    MlaDecodeSpec,
    declare_decode_params,
    emit_split_work,
    mla_decode_signature,
    num_partial_slots,
    open_decode_kernel,
    split_chunk,
    split_ranges,
    workspace_bytes,
)


def _spec(**kw):
    kw.setdefault("arch", "gfx950")
    kw.setdefault("num_heads", 128)
    return MlaDecodeSpec(**kw)


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


def test_spec_arch_defaults():
    s950, s942 = _spec(arch="gfx950"), _spec(arch="gfx942")
    assert (s950.bn(), s950.slots()) == (32, 4)
    assert (s942.bn(), s942.slots()) == (16, 3)
    assert _spec(block_n=16, kv_slots=3).bn() == 16
    assert _spec(block_n=16, kv_slots=3).slots() == 3


def test_spec_head_geometry():
    s = _spec(num_heads=64)  # HPW 16, W 4: one 64-head group
    assert (s.heads_per_wg(), s.head_groups(), s.threads()) == (64, 1, 256)
    s = _spec(num_heads=128, heads_per_wave=32)  # AITER layout
    assert (s.heads_per_wg(), s.head_groups()) == (128, 1)
    s = _spec(num_heads=128)  # HPW 16, W 4: two head groups
    assert s.head_groups() == 2
    assert _spec(num_heads=128, waves=8).head_groups() == 1
    assert _spec(num_heads=16, waves=1).head_groups() == 1
    s = _spec(num_heads=128, waves=8)  # 8 waves x 16 heads: one 128-head group
    assert (s.heads_per_wg(), s.head_groups(), s.threads()) == (128, 1, 512)


@pytest.mark.parametrize(
    "kw",
    [
        {"arch": "gfx90a"},
        {"route": "persistent"},
        {"num_heads": 72},
        {"num_heads": 0},
        {"num_heads": 16},  # default W*HPW = 64 does not divide 16
        {"heads_per_wave": 8},
        {"waves": 3},
        {"block_n": 24},
        {"kv_slots": 1},
        {"lazy_tau": -1.0},
        {"lazy_tau": float("nan")},
        {"lazy_tau": float("inf")},
        {"lazy_tau": C.MAX_LAZY_TAU + 1},  # 2^tau must stay far inside fp32
        {
            "lazy_tau": 0.1234567
        },  # the kernel name could not tell it from its neighbours
        {"num_heads": 96, "waves": 8},  # 128 heads per group
    ],
)
def test_spec_rejects(kw):
    with pytest.raises(ValueError):
        _spec(**kw)


def test_partial_dtype_is_a_per_arch_spec_knob():
    s = _spec(arch="gfx942", partial_dtype="bf16")
    assert s.kernel_name() == "mla_decode_split_gfx942_h128_pbf16"
    assert s.kernel_name() != _spec(arch="gfx942").kernel_name()
    assert _spec(arch="gfx950", partial_dtype="bf16").kernel_name().endswith("_pbf16")
    with pytest.raises(ValueError, match="gfx950"):
        _spec(arch="gfx950", partial_dtype="f16")
    with pytest.raises(ValueError, match="partial_dtype"):
        _spec(arch="gfx942", partial_dtype="f16")


def test_partial_dtype_changes_only_part_o_in_the_abi_and_workspace():
    f32, bf16 = _spec(arch="gfx942"), _spec(arch="gfx942", partial_dtype="bf16")
    sig_f, sig_b = mla_decode_signature(f32), mla_decode_signature(bf16)
    assert [a["name"] for a, b in zip(sig_f, sig_b) if a != b] == ["part_o"]
    assert [a.name for a in C.mla_decode_args("bf16") if a.dtype == "bf16"] == [
        "q", "kv", "out", "part_o",
    ]  # fmt: skip
    b, p = open_decode_kernel(bf16)
    assert p.part_o.type.pointee.name == "bf16"
    assert open_decode_kernel(f32)[1].part_o.type.pointee.name == "f32"
    ws_f, ws_b = workspace_bytes(f32, 4, 8), workspace_bytes(bf16, 4, 8)
    assert ws_b["part_o"] * 2 == ws_f["part_o"] == 4 * 8 * 128 * 512 * 4
    assert ws_b["part_lse"] == ws_f["part_lse"]


def test_lazy_tau_is_bounded_and_named_per_value():
    assert _spec(lazy_tau=C.MAX_LAZY_TAU).lazy_tau == 64.0
    taus = (0.0, 0.5, 1.0, 8.0, 16.0, 32.0, 0.123456, 63.5)
    names = {_spec(lazy_tau=t).kernel_name() for t in taus}
    assert len(names) == len(taus)
    assert _spec(lazy_tau=0.123456).kernel_name().endswith("_tau0p123456")


def test_kernel_name_encodes_non_default_knobs_only():
    assert _spec().kernel_name() == "mla_decode_split_gfx950_h128"
    # An explicit value equal to the arch default names the same kernel.
    assert _spec(block_n=32, kv_slots=4).kernel_name() == _spec().kernel_name()
    assert (
        _spec(arch="gfx942", block_n=16).kernel_name() == "mla_decode_split_gfx942_h128"
    )
    n = _spec(
        num_heads=256,
        heads_per_wave=32,
        waves=8,
        block_n=64,
        kv_slots=3,
        lazy_tau=0.5,
        route="streamk",
    )
    assert n.kernel_name() == "mla_decode_streamk_gfx950_h256_hpw32_w8_bn64_s3_tau0p5"
    names = {
        _spec(**kw).kernel_name()
        for kw in (
            {},
            {"heads_per_wave": 32},
            {"waves": 8},
            {"block_n": 64},
            {"kv_slots": 3},
            {"lazy_tau": 8.0},
            {"route": "streamk"},
        )
    }
    assert len(names) == 7


# ---------------------------------------------------------------------------
# ABI
# ---------------------------------------------------------------------------


def test_abi_order_and_signature():
    assert [a.name for a in MLA_DECODE_ARGS] == [
        "q", "kv", "kv_indptr", "kv_indices", "out", "lse", "part_o", "part_lse",
        "sm_scale", "kv_row_stride", "num_batches", "num_splits",
    ]  # fmt: skip
    sig = mla_decode_signature(_spec())
    assert [s["name"] for s in sig] == [a.name for a in MLA_DECODE_ARGS]
    from rocke.runtime.packing import kernarg_slots

    slots = kernarg_slots(sig)
    # 8 pointers (8 B) then f32 + 3 x i32 (4 B each): no padding, 80 bytes.
    assert [s.offset for s in slots] == [0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76]
    assert [s.size for s in slots] == [8] * 8 + [4] * 4


def test_declared_params_match_signature():
    b, p = open_decode_kernel(_spec())
    assert [v.name for v in b.kernel.params] == [a.name for a in MLA_DECODE_ARGS]
    assert b.kernel.name == _spec().kernel_name()
    assert b.kernel.attrs["max_workgroup_size"] == 256
    assert p.num_splits is not None and p.q is not None


# ---------------------------------------------------------------------------
# Route split model
# ---------------------------------------------------------------------------


def test_split_chunk_equals_roundup_of_ceil():
    for n in range(0, 300):
        for S in (1, 2, 3, 5, 7, 16, 33):
            for bn in (16, 32, 64):
                direct = ((-(-n // S)) + bn - 1) // bn * bn
                assert split_chunk(n, S, bn) == direct, (n, S, bn)


def _check_ranges(lens, S, bn):
    rs = split_ranges(lens, S, bn)
    assert len(rs) == len(lens)
    for n, row in zip(lens, rs):
        assert len(row) == S
        pos = 0
        for t0, t1 in row:
            assert 0 <= t0 <= t1 <= n
            if t0 < t1:
                # covers contiguously, in order, once; starts on a tile boundary
                assert t0 == pos and t0 % bn == 0
                pos = t1
        assert pos == n  # covered exactly once (len 0: nothing, pos 0)
        covered = sum(t1 - t0 for t0, t1 in row)
        assert covered == n
        # every non-empty split but the last non-empty one is whole tiles
        live = [(t0, t1) for t0, t1 in row if t0 < t1]
        for t0, t1 in live[:-1]:
            assert (t1 - t0) % bn == 0
        # empties are trailing only
        flags = [t0 == t1 for t0, t1 in row]
        assert flags == sorted(flags)
        # the chunk is the max of the live range sizes
        chunk = split_chunk(n, S, bn)
        assert all(t1 - t0 <= chunk for t0, t1 in row)


@pytest.mark.parametrize("bn", [16, 32])
def test_split_ranges_random_ragged(bn):
    rng = random.Random(1234 + bn)
    for _ in range(300):
        B = rng.randint(1, 9)
        lens = [
            rng.choice([0, 1, bn - 1, bn, bn + 1, rng.randint(0, 5000)])
            for _ in range(B)
        ]
        S = rng.choice([1, 2, 3, 4, 7, 16, 64])
        _check_ranges(lens, S, bn)


def test_split_ranges_edge_cases():
    # len 0 and len 1; all splits empty except (len 1) the first
    assert split_ranges([0], 4, 32) == [[(0, 0)] * 4]
    assert split_ranges([1], 4, 32) == [[(0, 1), (1, 1), (1, 1), (1, 1)]]
    # S larger than tiles: trailing empty splits
    assert split_ranges([40], 8, 16) == [[(0, 16), (16, 32), (32, 40)] + [(40, 40)] * 5]
    # S == 1 is the whole row
    assert split_ranges([123, 0, 7], 1, 32) == [[(0, 123)], [(0, 0)], [(0, 7)]]
    # exact multiple
    assert split_ranges([128], 4, 32) == [[(0, 32), (32, 64), (64, 96), (96, 128)]]
    # uneven: 100 tokens, S=3, bn=16 -> chunk 48
    assert split_ranges([100], 3, 16) == [[(0, 48), (48, 96), (96, 100)]]


def test_split_ranges_rejects_bad_args():
    with pytest.raises(ValueError):
        split_ranges([10], 0, 16)
    with pytest.raises(ValueError):
        split_ranges([-1], 2, 16)


def test_slots_and_workspace_split():
    s = _spec(num_heads=128)
    assert num_partial_slots(s, 4, 1) == 0  # S == 1: direct, no partials
    assert num_partial_slots(s, 4, 8) == 32
    ws = workspace_bytes(s, 4, 8)
    assert ws == {"part_o": 32 * 128 * 512 * 4, "part_lse": 32 * 128 * 4}
    assert workspace_bytes(s, 4, 1) == {"part_o": 0, "part_lse": 0}
    with pytest.raises(ValueError):
        num_partial_slots(s, 4, 0)


def test_slots_and_workspace_streamk():
    s = _spec(num_heads=64, route="streamk")
    assert num_partial_slots(s, 7, 100) == 200
    assert workspace_bytes(s, 7, 100) == {
        "part_o": 200 * 64 * 512 * 4,
        "part_lse": 200 * 64 * 4,
    }


# ---------------------------------------------------------------------------
# IR twin: build + lower (device equivalence is test_mla_decode_common_numeric.py)
# ---------------------------------------------------------------------------


def _probe_kernel(spec):
    """Kernel storing t0, t1, len, slot, direct of one workgroup as f32."""
    b, p = open_decode_kernel(spec)
    work = emit_split_work(b, p, spec, b.block_id_y(), b.block_id_z())
    one, zero = b.const_f32(1.0), b.const_f32(0.0)
    vals = [
        b.sitofp_f32(work.t0),
        b.sitofp_f32(work.t1),
        b.sitofp_f32(work.len_b),
        b.sitofp_f32(work.slot),
        b.select(work.direct, one, zero),
        b.sitofp_f32(work.kv_row0),
    ]
    base = b.mul(work.slot, b.const_i32(len(vals)))
    for i, v in enumerate(vals):
        b.global_store(p.part_lse, b.add(base, b.const_i32(i)), v, align=4)
    return b.kernel


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_emit_split_work_builds_and_lowers(arch):
    from rocke.helpers.compile import compile_kernel

    spec = _spec(arch=arch)
    art = compile_kernel(_probe_kernel(spec), arch=arch, capture_ir_text=False)
    llvm = art.llvm_text
    assert art.hsaco_bytes > 0
    assert f"@{spec.kernel_name()}" in llvm
    # the chunk arithmetic divides by S * BN at run time (no constant folding of S)
    assert "sdiv" in llvm or "udiv" in llvm


def test_streamk_spec_refuses_split_emitter():
    spec = _spec(route="streamk")
    b, p = open_decode_kernel(spec)
    with pytest.raises(ValueError):
        emit_split_work(b, p, spec, b.block_id_y(), b.block_id_z())


def test_module_exports():
    for name in C.__all__:
        assert hasattr(C, name), name


def test_lse_from_log2_state():
    import math

    # lse of two equal scores 3.0 (natural) in the log2 domain: m = 3*log2(e), l = 2
    m = 3.0 * C.LOG2E
    assert abs(C.lse_from_log2_state(m, 2.0) - (3.0 + math.log(2.0))) < 1e-12
    assert C.lse_from_log2_state(0.0, 0.0) == -math.inf
