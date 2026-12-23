# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests of the MLA decode merge kernel and the numpy reference chain.

The merge kernel's numerics run on a device (``test_mla_decode_merge_numeric.py``);
here: the builder, its admission and launch geometry, that it compiles for both
archs, and the host reference the device tests compare against
(partials -> merge must equal the whole-op reference, empty splits included).
"""

from __future__ import annotations

import numpy as np
import pytest

from builders.mla.ref_mla_decode import (
    make_decode_problem,
    ref_mla_decode,
    ref_mla_decode_merge,
    ref_mla_decode_partials,
)
from kernels.mla.mla_decode_merge import (
    DIM_SPLITS,
    MLA_DECODE_MERGE_ARGS,
    build_mla_decode_merge,
    merge_index_extent_ok,
    mla_decode_merge_block,
    mla_decode_merge_grid,
    mla_decode_merge_name,
    mla_decode_merge_signature,
    supports_mla_decode_merge,
)

ARCHS = ("gfx942", "gfx950")


def test_admission():
    assert supports_mla_decode_merge("gfx950", 128)[0]
    assert supports_mla_decode_merge("gfx942", 64, slot_waves=2)[0]
    for args in (
        ("gfx90a", 128),
        ("gfx950", 72),
        ("gfx950", 0),
        ("gfx950", 128, "split", 3),
        ("gfx950", 128, "split", 16),
        ("gfx950", 128, "split", 0),
    ):
        ok, why = supports_mla_decode_merge(*args)
        assert not ok and why, args
    assert supports_mla_decode_merge("gfx950", 16, "split", 1)[0]
    # streamk merge arrives with the streamk route
    ok, why = supports_mla_decode_merge("gfx950", 128, "streamk")
    assert not ok and "streamk" in why
    with pytest.raises(ValueError):
        build_mla_decode_merge("gfx950", 72)


def test_geometry_and_names():
    assert DIM_SPLITS == 2
    assert mla_decode_merge_grid(128, 5) == (128, 5, 2)
    assert mla_decode_merge_block() == (256, 1, 1)
    assert mla_decode_merge_block(2) == (128, 1, 1)
    assert mla_decode_merge_name("gfx950", 128) == "mla_decode_merge_split_gfx950_h128"
    assert mla_decode_merge_name("gfx950", 128, slot_waves=2).endswith("_sw2")
    assert (
        mla_decode_merge_name("gfx942", 128, partial_dtype="bf16")
        == "mla_decode_merge_split_gfx942_h128_pbf16"
    )
    assert mla_decode_merge_name(
        "gfx942", 128, slot_waves=2, partial_dtype="bf16"
    ).endswith("_pbf16_sw2")


def test_partial_dtype_admission_and_abi():
    ok, why = supports_mla_decode_merge("gfx942", 128, partial_dtype="f16")
    assert not ok and "partial_dtype" in why
    with pytest.raises(ValueError, match="partial_dtype"):
        build_mla_decode_merge("gfx942", 128, partial_dtype="f16")
    f32, bf16 = mla_decode_merge_signature(), mla_decode_merge_signature("bf16")
    assert [s["name"] for s in f32] == [s["name"] for s in bf16]
    assert [s["name"] for s, t in zip(f32, bf16) if s != t] == ["part_o"]


def test_index_extent():
    # slots * H * 512 elements must stay below 2**31
    assert merge_index_extent_ok(128, 32767)
    assert not merge_index_extent_ok(128, 32768)
    assert merge_index_extent_ok(64, 65535)
    assert not merge_index_extent_ok(64, 65536)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("hw", [1, 2, 4, 8])
def test_params_match_signature_and_compile(arch, hw):
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.packing import kernarg_slots

    kernel = build_mla_decode_merge(arch, 128, "split", slot_waves=hw)
    sig = mla_decode_merge_signature()
    assert [p.name for p in kernel.params] == [a.name for a in MLA_DECODE_MERGE_ARGS]
    assert [s["name"] for s in sig] == [a.name for a in MLA_DECODE_MERGE_ARGS]
    # 5 pointers then 2 i32: 48 bytes
    slots = kernarg_slots(sig)
    assert slots[-1].offset + slots[-1].size == 5 * 8 + 2 * 4
    assert kernel.attrs["max_workgroup_size"] == 64 * hw
    art = compile_kernel(kernel, arch=arch, capture_ir_text=False)
    assert art.hsaco_bytes > 0
    # one 16 B load of part_o per slot
    assert "load <4 x float>" in art.llvm_text


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("hw", [1, 4])
def test_bf16_partials_compile_to_8_byte_loads(arch, hw):
    """With bf16 partials a lane loads its four dims as one 8 B vector per slot."""
    from rocke.helpers.compile import compile_kernel

    kernel = build_mla_decode_merge(
        arch, 128, "split", slot_waves=hw, partial_dtype="bf16"
    )
    assert [p.name for p in kernel.params] == [a.name for a in MLA_DECODE_MERGE_ARGS]
    art = compile_kernel(kernel, arch=arch, capture_ir_text=False)
    assert art.hsaco_bytes > 0
    assert "load <4 x bfloat>" in art.llvm_text
    assert "load <4 x float>" not in art.llvm_text


def test_reference_partials_round_to_bf16_on_request():
    prob = _problem([40, 7], H=16, seed=3)
    args = (
        prob["q"], prob["kv"], prob["kv_indptr"], prob["kv_indices"],
        prob["sm_scale"], 2, 16,
    )  # fmt: skip
    exact_o, exact_lse = ref_mla_decode_partials(*args)
    rounded_o, rounded_lse = ref_mla_decode_partials(*args, partial_dtype="bf16")
    np.testing.assert_array_equal(rounded_lse, exact_lse)  # lse stays fp32
    live = ~np.isnan(exact_o)
    assert (rounded_o[live] != exact_o[live]).any()  # not a no-op ...
    np.testing.assert_allclose(  # ... and within one bf16 rounding step
        rounded_o[live], exact_o[live], rtol=2.0**-8, atol=1e-30
    )


def _problem(lens, H=16, seed=0):
    return make_decode_problem(lens, H, seed=seed)


@pytest.mark.parametrize("S", [1, 2, 3, 8, 33])
@pytest.mark.parametrize("bn", [16, 32])
def test_partials_then_merge_equals_whole_op(S, bn):
    """The reference chain is self-consistent on ragged lengths with empty splits."""
    lens = [0, 1, bn - 1, bn, bn + 1, 97, 300]
    p = _problem(lens, H=16, seed=S)
    want_o, want_lse = ref_mla_decode(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"]
    )
    part_o, part_lse = ref_mla_decode_partials(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"], S, bn
    )
    got_o, got_lse = ref_mla_decode_merge(part_o, part_lse, len(lens), S)
    np.testing.assert_allclose(got_o, want_o, rtol=1e-4, atol=1e-5)
    # -inf rows (len 0) must agree exactly, finite rows to float tolerance
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(want_lse))
    fin = np.isfinite(want_lse)
    np.testing.assert_allclose(got_lse[fin], want_lse[fin], rtol=1e-5, atol=1e-4)
    # empty rows are exactly zero
    assert not got_o[0].any() and np.isneginf(got_lse[0]).all()


@pytest.mark.parametrize("P", [1, 2, 3, 7, 16, 40])
@pytest.mark.parametrize("bn", [16, 32])
def test_stream_partials_then_merge_equals_whole_op(P, bn):
    """Route streamk: direct rows + merged rows reproduce the whole-op reference, with
    P above the tile count (empty workgroups), length-0 rows and straddling rows."""
    from builders.mla.ref_mla_decode import (
        ref_mla_decode_merge_stream,
        ref_mla_decode_stream,
    )

    lens = [0, 1, bn - 1, bn, bn + 1, 97, 300, 0, 5 * bn]
    p = _problem(lens, H=16, seed=P)
    want_o, want_lse = ref_mla_decode(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"]
    )
    part_o, part_lse, dir_o, dir_lse = ref_mla_decode_stream(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"], P, bn
    )
    mrg_o, mrg_lse = ref_mla_decode_merge_stream(part_o, part_lse, lens, P, bn)
    # every row is produced by exactly one of the two paths
    direct = ~np.isnan(dir_o).any(axis=(1, 2))
    merged = ~np.isnan(mrg_o).any(axis=(1, 2))
    assert np.array_equal(direct ^ merged, np.ones(len(lens), dtype=bool))
    got_o = np.where(direct[:, None, None], dir_o, mrg_o)
    got_lse = np.where(direct[:, None], dir_lse, mrg_lse)
    np.testing.assert_allclose(got_o, want_o, rtol=1e-4, atol=1e-5)
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(want_lse))
    fin = np.isfinite(want_lse)
    np.testing.assert_allclose(got_lse[fin], want_lse[fin], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("hw", [1, 4])
def test_streamk_merge_builds_and_compiles(arch, hw):
    from rocke.helpers.compile import compile_kernel

    assert not supports_mla_decode_merge(arch, 128, "streamk")[0]  # needs block_n
    kernel = build_mla_decode_merge(arch, 128, "streamk", slot_waves=hw, block_n=16)
    assert [p.name for p in kernel.params] == [a.name for a in MLA_DECODE_MERGE_ARGS]
    assert mla_decode_merge_name(arch, 128, "streamk", hw, 16) == kernel.name
    assert compile_kernel(kernel, arch=arch, capture_ir_text=False).hsaco_bytes > 0


def test_empty_split_slots_are_not_read():
    """NaN ``part_o`` under ``part_lse = -inf`` (an unwritten slot) must not leak."""
    p = _problem([40], H=16)
    part_o, part_lse = ref_mla_decode_partials(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"], 8, 16
    )
    assert np.isnan(part_o[3:]).all() and np.isneginf(part_lse[3:]).all()
    out, lse = ref_mla_decode_merge(part_o, part_lse, 1, 8)
    assert np.isfinite(out).all() and np.isfinite(lse).all()


def test_reference_matches_direct_softmax():
    """Whole-op reference against an independent float64 softmax over one row."""
    p = _problem([37], H=16, seed=5)
    out, lse = ref_mla_decode(
        p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], p["sm_scale"]
    )
    rows = p["kv_indices"][:37]
    k = p["kv"][rows, :576].astype(np.float64)
    s = (p["q"][0].astype(np.float64) @ k.T) * float(p["sm_scale"])
    w = np.exp(s - s.max(1, keepdims=True))
    np.testing.assert_allclose(
        out[0], (w @ k[:, :512]) / w.sum(1, keepdims=True), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        lse[0], s.max(1) + np.log(w.sum(1)), rtol=1e-5, atol=1e-5
    )
