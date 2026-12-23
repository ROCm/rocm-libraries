# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests of the MLA decode host plan and dispatch candidates.

The plan is pure arithmetic and is tested directly. The candidates are tested
against stand-in arch modules (``supports_mla_decode_<arch>`` /
``build_mla_decode_fwd_<arch>``) so the selection policy is checked on its own;
the real main kernels are covered by their own tests.
"""

from __future__ import annotations

import dataclasses
import sys
import types
from math import ceil

import pytest
from rocke.dispatch.core import CandidateRegistry

from dispatch.mla import MLA_DIM_VOCABULARY, MLARequest, mla_candidates, mla_decode_plan
from dispatch.mla import decode as D
from dispatch.mla.common import FAMILY
from kernels.mla._mla_decode_common import MlaDecodeSpec


def _decode_req(**kw) -> MLARequest:
    base = dict(
        num_heads=128,
        total_q=8,
        num_seqs=8,
        max_seqlen_k=2048,
        arch="gfx950",
        d_nope=512,
        d_rope=64,
        d_v=512,
        kv_lora_rank=512,
        page_block_size=1,
        num_cus=256,
        num_kv_blocks=8 * 2048,
        op="mla_decode_fwd",
        absorbed_query=True,
    )
    base.update(kw)
    return MLARequest(**base)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def test_default_specs():
    s = D.default_decode_spec("gfx950", 128)
    assert (s.heads_per_wave, s.waves, s.head_groups()) == (16, 8, 1)
    s = D.default_decode_spec("gfx942", 128)
    assert (s.heads_per_wave, s.waves, s.head_groups()) == (32, 4, 1)
    s = D.default_decode_spec("gfx950", 64)
    assert (s.heads_per_wave, s.waves, s.head_groups()) == (16, 4, 1)
    s = D.default_decode_spec("gfx942", 64)
    assert (s.heads_per_wave, s.waves, s.head_groups()) == (16, 4, 1)
    # the shipped kernels run with the lazy-rescale threshold
    assert D.default_decode_spec("gfx942", 128).lazy_tau == 32.0
    assert D.default_decode_spec("gfx942", 64).lazy_tau == 32.0
    assert D.default_decode_spec("gfx950", 64).lazy_tau == 16.0
    assert D.default_decode_spec("gfx950", 128).lazy_tau == 32.0
    assert D.default_decode_spec("gfx950", 128, narrow=True).lazy_tau == 32.0


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("H", [16, 32, 48, 72, 96, 192, 256, 512])
def test_only_the_verified_head_counts_are_planned(arch, H):
    """Only H in (64, 128) has a GPU-verified kernel layout: any other count is refused with
    the list, not planned into a layout no kernel runs."""
    with pytest.raises(ValueError, match=r"num_heads=\d+.*\(64, 128\)"):
        D.default_decode_spec(arch, H)
    with pytest.raises(ValueError, match=r"\(64, 128\)"):
        mla_decode_plan(arch, H, 8, 2048, 256)


@pytest.mark.parametrize(
    "arch,H,B,ctx,cus,split",
    [
        ("gfx942", 128, 1, 32768, 304, True),
        ("gfx942", 128, 1, 512, 304, True),
        ("gfx950", 128, 1, 512, 256, True),
        ("gfx942", 64, 32, 512, 304, True),
        ("gfx942", 64, 32, 8192, 304, True),
        ("gfx950", 128, 8, 2048, 256, True),
        ("gfx950", 64, 32, 32768, 256, True),
        # more rows than CUs: no split, no merge
        ("gfx942", 64, 400, 4096, 304, False),
        ("gfx950", 128, 256, 8192, 256, False),
        # unknown CU count falls back to the arch default
        ("gfx950", 128, 8, 8192, 0, True),
    ],
)
def test_plan_geometry(arch, H, B, ctx, cus, split):
    plan = mla_decode_plan(arch, H, B, ctx, cus)
    S = plan.num_splits
    assert (S > 1) == split
    spec = plan.spec
    assert plan.main_grid == (spec.head_groups(), B, S)
    assert plan.main_block == (spec.threads(), 1, 1)
    assert plan.merge == split
    if split:
        assert plan.merge_grid == (H, B, 2)
        assert plan.merge_block == (64 * plan.merge_slot_waves, 1, 1)
        assert plan.num_slots == B * S
        part_bytes = 2  # both archs store bf16 partials
        assert spec.partial_dtype == "bf16"
        assert plan.workspace == {
            "part_o": B * S * H * 512 * part_bytes,
            "part_lse": B * S * H * 4,
        }
    else:
        assert plan.merge_grid is None and plan.num_slots == 0
        assert plan.workspace == {"part_o": 0, "part_lse": 0}


def test_override_and_extent_cap():
    assert mla_decode_plan("gfx950", 128, 8, 2048, 256, num_splits=64).num_splits == 64
    assert mla_decode_plan("gfx950", 128, 8, 2048, 256, num_splits=1).merge is False
    # 1000 rows x H=128 x S=64 x 512 f32 elements overflows 32-bit part_o offsets
    with pytest.raises(ValueError, match="32-bit"):
        mla_decode_plan("gfx950", 128, 1000, 4096, 256, num_splits=64)
    # the rule never picks such an S itself
    plan = mla_decode_plan("gfx950", 128, 1000, 4096, 4096)
    assert plan.num_slots * 128 * 512 <= (1 << 31) - 1
    with pytest.raises(ValueError):
        mla_decode_plan("gfx950", 128, 8, 2048, 256, num_splits=0)


def test_streamk_plan():
    spec = MlaDecodeSpec(arch="gfx942", num_heads=128, route="streamk")  # 2 head groups
    plan = mla_decode_plan("gfx942", 128, 8, 4096, 304, "streamk", spec=spec)
    assert plan.num_splits == 304 // 2
    assert plan.main_grid == (2, 152, 1)
    assert plan.num_slots == 2 * 152 and plan.merge
    # tiny problem: one persistent workgroup per tile at most
    plan = mla_decode_plan("gfx942", 128, 1, 40, 304, "streamk", spec=spec)
    assert plan.num_splits == ceil(40 / 16)
    one = mla_decode_plan("gfx942", 128, 1, 16, 304, "streamk", spec=spec)
    assert one.num_splits == 1 and not one.merge
    # the merge of a streamk plan is built for the spec's tile
    assert (
        plan.merge_grid == (128, 1, 2)
        and plan.workspace["part_o"] == 2 * 3 * 128 * 512 * 4
    )


def test_streamk_plan_extent_checks():
    spec = MlaDecodeSpec(arch="gfx942", num_heads=128, route="streamk")
    with pytest.raises(ValueError, match="32-bit"):
        mla_decode_plan(
            "gfx942", 128, 4096, 8192, 304, "streamk", spec=spec, num_splits=40000
        )


def test_plan_argument_checks():
    with pytest.raises(ValueError):
        mla_decode_plan("gfx90a", 128, 1, 10, 100)
    with pytest.raises(ValueError):
        mla_decode_plan("gfx950", 128, 0, 10, 100)
    with pytest.raises(ValueError):
        mla_decode_plan("gfx950", 128, 1, 10, 100, "persistent")
    with pytest.raises(ValueError):
        mla_decode_plan(
            "gfx950", 128, 1, 10, 100, spec=MlaDecodeSpec(arch="gfx942", num_heads=128)
        )


# ---------------------------------------------------------------------------
# Candidates (stand-in arch modules)
# ---------------------------------------------------------------------------


def test_query_and_output_offsets_are_refused_past_32_bits():
    # q and out are addressed with 32-bit element offsets: B * H * 576 must stay below 2**31
    last = ((1 << 31) - 1) // (128 * 576)
    mla_decode_plan("gfx950", 128, last, 64, 256)
    with pytest.raises(ValueError, match="32-bit"):
        mla_decode_plan("gfx950", 128, last + 1, 64, 256)
    with pytest.raises(ValueError, match="32-bit"):
        mla_decode_plan("gfx950", 128, last + 1, 64, 256, "streamk")


def test_route_auto_falls_back_to_split_when_streamk_cannot_be_addressed():
    # ragged rows at this size choose streamk, but P workgroups over 9.2M tiles overflow the
    # 32-bit segment arithmetic: route auto plans split (S = 1), an explicit streamk is refused
    from dispatch.mla.decode_rule import choose_route

    B, L, mean = 9000, 32768, 8192
    assert choose_route("gfx950", 64, B, L, 256, mean_len=mean) == "streamk"
    plan = mla_decode_plan("gfx950", 64, B, L, 256, mean_len=mean)
    assert plan.route == "split"
    with pytest.raises(ValueError, match="overflow"):
        mla_decode_plan("gfx950", 64, B, L, 256, "streamk", mean_len=mean)


@pytest.fixture
def registry(monkeypatch):
    """A fresh registry holding both archs' decode candidates over stand-in modules."""
    verdicts = {}
    for arch in ("gfx942", "gfx950"):
        mod = types.ModuleType(f"kernels.mla.mla_decode_{arch}")
        verdicts[arch] = (True, "supported")
        setattr(mod, f"supports_mla_decode_{arch}", lambda spec, _a=arch: verdicts[_a])
        setattr(
            mod,
            f"build_mla_decode_fwd_{arch}",
            lambda spec, _a=arch: ("kernel", _a, spec),
        )
        monkeypatch.setitem(sys.modules, f"kernels.mla.mla_decode_{arch}", mod)
    reg = CandidateRegistry(
        FAMILY, dim_vocabulary=MLA_DIM_VOCABULARY, require_build=True
    )
    D.register(reg)
    reg.verdicts = verdicts
    return reg


def test_registers_one_candidate_per_arch(registry):
    names = sorted(c.name for c in registry.candidates())
    assert names == ["mla_decode_fwd_gfx942", "mla_decode_fwd_gfx950"]
    for c in registry.candidates():
        assert c.family == FAMILY and not c.opt_in and c.build is not None


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_selects_and_gives_the_plan_grid(registry, arch):
    req = _decode_req(arch=arch, num_cus=304 if arch == "gfx942" else 256)
    cand = registry.select(req)
    assert cand.name == f"mla_decode_fwd_{arch}"
    spec = cand.select_spec(req)
    plan = mla_decode_plan(arch, 128, 8, 2048, req.num_cus)
    assert spec == plan.spec
    assert cand.grid(spec, req) == plan.main_grid
    assert cand.block(spec) == plan.main_block
    assert cand.build(spec, arch) == ("kernel", arch, spec)
    assert [a["name"] for a in cand.signature(spec)][:2] == ["q", "kv"]


@pytest.mark.parametrize(
    "overrides,why",
    [
        ({"op": "mla_prefill_fwd"}, "op"),
        ({"total_q": 16}, "one query token"),
        ({"absorbed_query": False}, "absorbed"),
        ({"num_heads": 72}, "num_heads"),
        ({"num_heads": 32}, "(64, 128)"),
        ({"num_heads": 256}, "(64, 128)"),
        ({"page_block_size": 16}, "page_block_size"),
        ({"d_nope": 128, "d_v": 128}, "d_nope"),
        ({"dtype": "fp16"}, "dtype"),
        ({"max_seqlen_k": 0}, "max_seqlen_k"),
    ],
)
def test_refuses_what_it_does_not_serve(registry, overrides, why):
    cand = registry.get("mla_decode_fwd_gfx950")
    ok, reason = cand.admits(_decode_req(**overrides))
    assert not ok and why in reason, reason


def test_arch_and_kernel_admission_are_respected(registry):
    gfx942 = registry.get("mla_decode_fwd_gfx942")
    assert not gfx942.admits(_decode_req(arch="gfx950"))[0]
    registry.verdicts["gfx950"] = (False, "kernel says no")
    ok, why = registry.get("mla_decode_fwd_gfx950").admits(_decode_req())
    assert not ok and "kernel says no" in why


def test_causal_flag_is_irrelevant_to_decode(registry):
    c = registry.get("mla_decode_fwd_gfx950")
    assert c.admits(_decode_req(causal=True))[0]
    assert c.admits(_decode_req(causal=False))[0]


def test_a_batch_past_the_32_bit_query_offsets_is_refused(registry):
    req = _decode_req(num_seqs=100000, total_q=100000, max_seqlen_k=64, num_cus=256)
    ok, why = registry.get("mla_decode_fwd_gfx950").admits(req)
    assert not ok and "32-bit" in why


def test_num_cus_zero_resolves_the_live_device(registry, monkeypatch):
    # the plan's split count is sized to one wave of the device's CUs, as the prefill candidate resolves it
    cand = registry.get("mla_decode_fwd_gfx950")
    req = _decode_req(num_seqs=1, total_q=1, max_seqlen_k=32768, num_cus=0)
    monkeypatch.setattr(D, "resolve_num_cus", lambda arch, n: 128 if n <= 0 else n)
    small = mla_decode_plan("gfx950", 128, 1, 32768, 128)
    assert cand.grid(cand.select_spec(req), req) == small.main_grid
    assert cand.select_spec(req) == small.spec
    # no device of the arch: the full part
    monkeypatch.setattr(D, "resolve_num_cus", lambda arch, n: n)
    full = mla_decode_plan("gfx950", 128, 1, 32768, 256)
    assert cand.grid(cand.select_spec(req), req) == full.main_grid
    assert full.main_grid != small.main_grid
    # a request that names the count keeps it
    named = _decode_req(num_seqs=1, total_q=1, max_seqlen_k=32768, num_cus=128)
    assert cand.grid(cand.select_spec(named), named) == small.main_grid


@pytest.mark.parametrize("arch,cus", [("gfx950", 256), ("gfx942", 304)])
@pytest.mark.parametrize("H", [64, 128])
def test_real_registry_serves_decode(arch, cus, H):
    """``dispatch_mla`` over the shipped registry selects the arch's decode kernel."""
    from dispatch.mla import MLA_REGISTRY, dispatch_mla, dispatch_mla_all

    req = _decode_req(arch=arch, num_cus=cus, num_heads=H)
    result = dispatch_mla(req)
    plan = mla_decode_plan(arch, H, 8, 2048, cus)
    assert result.candidate.name == f"mla_decode_fwd_{arch}"
    assert result.spec == plan.spec
    if H != 128:
        # the plan adds only the launch-dependent knobs (partial dtype; kv_nt for large pools)
        assert dataclasses.replace(
            plan.spec, partial_dtype="f32", kv_nt=False
        ) == D.default_decode_spec(arch, H)
    assert result.grid == plan.main_grid and result.block == plan.main_block
    assert result.kernel_id.op == "mla_decode_fwd"
    assert MLA_REGISTRY.resolve(result.kernel_id) is result.candidate
    assert result.candidate.built(result.spec, arch).name == result.spec.kernel_name()
    # no prefill candidate competes for a decode request
    results = dispatch_mla_all(req)
    assert {r.candidate.name for r in results} == {f"mla_decode_fwd_{arch}"}
    assert (
        results[0].spec == result.spec
    )  # the shipped spec comes first, then the tested knob variants
    assert len({r.spec for r in results}) == len(results)


def test_gfx950_h128_takes_narrow_workgroups_while_fixed_time_dominates():
    # small launch: the 4-wave kernel over two head groups, same S, one wave of workgroups
    narrow = mla_decode_plan("gfx950", 128, 1, 2048, 256)
    assert (narrow.spec.heads_per_wave, narrow.spec.waves) == (16, 4)
    assert narrow.spec.head_groups() == 2
    assert narrow.main_grid == (2, 1, narrow.num_splits)
    assert 2 * narrow.num_splits <= 256
    # throughput launch: the 8-wave kernel, one head group
    wide = mla_decode_plan("gfx950", 128, 32, 8192, 256)
    assert (wide.spec.heads_per_wave, wide.spec.waves) == (16, 8)
    assert wide.main_grid == (1, 32, wide.num_splits)
    # a forced S is kept and picks the kernel by the same test
    assert mla_decode_plan("gfx950", 128, 8, 2048, 256, num_splits=16).spec.waves == 4
    assert mla_decode_plan("gfx950", 128, 8, 2048, 256, num_splits=17).spec.waves == 8
    # the other head counts do not change kernel with the launch
    # gfx942: 16 heads per wave over two head groups for few rows, the AITER layout (32 per wave) for many
    few = mla_decode_plan("gfx942", 128, 1, 2048, 304)
    assert (few.spec.heads_per_wave, few.spec.waves, few.spec.head_groups()) == (
        16,
        4,
        2,
    )
    assert few.main_grid == (2, 1, few.num_splits)
    assert 2 * few.num_splits <= 304  # S re-derived for two head groups: one wave
    many = mla_decode_plan("gfx942", 128, 32, 8192, 304)
    assert (many.spec.heads_per_wave, many.spec.head_groups()) == (32, 1)
    assert mla_decode_plan("gfx950", 64, 1, 2048, 256).spec.waves == 4
    assert mla_decode_plan("gfx950", 64, 1, 2048, 256).spec.head_groups() == 1
    # an explicit spec is honoured
    wide_spec = D.default_decode_spec("gfx950", 128)
    assert (
        mla_decode_plan("gfx950", 128, 1, 2048, 256, spec=wide_spec).spec == wide_spec
    )


def test_split_never_adds_a_partial_wave():
    for arch, cus in (("gfx942", 304), ("gfx950", 256)):
        for H in (64, 128):
            for B in (1, 2, 3, 8, 24, 32, 100, 300):
                plan = mla_decode_plan(arch, H, B, 32768, cus)
                g = plan.main_grid
                assert g[0] * g[1] * g[2] <= max(cus, g[0] * B), (arch, H, B, g)


def test_gfx942_pool_limit_is_a_clear_refusal():
    from dispatch.mla import MLA_REGISTRY

    cand = MLA_REGISTRY.get("mla_decode_fwd_gfx942")
    limit_rows = 0x7FFF0000 // 1152
    ok, _ = cand.admits(
        _decode_req(arch="gfx942", num_cus=304, num_kv_blocks=limit_rows)
    )
    assert ok
    ok, why = cand.admits(
        _decode_req(arch="gfx942", num_cus=304, num_kv_blocks=limit_rows + 1)
    )
    assert not ok and "32-bit" in why and "exceeds" in why
    ok, why = cand.admits(_decode_req(arch="gfx942", num_cus=304, num_kv_blocks=0))
    assert not ok and "num_kv_blocks" in why
    # a request carries no row stride: it is admitted as dense 576-element rows, and a padded pool
    # that crosses the extent is refused at launch, with the real stride (the runner applies the same gate)
    padded_rows = limit_rows - 100
    assert cand.admits(
        _decode_req(arch="gfx942", num_cus=304, num_kv_blocks=padded_rows)
    )[0]
    D.check_launch("gfx942", padded_rows, 576)
    with pytest.raises(ValueError, match="32-bit"):
        D.check_launch("gfx942", padded_rows, 640)
    # gfx950 addresses the pool in 64 bits: no limit
    assert MLA_REGISTRY.get("mla_decode_fwd_gfx950").admits(
        _decode_req(num_kv_blocks=1 << 26)
    )[0]


def test_prefill_candidates_do_not_serve_decode_requests():
    """The decode request shape never matches a prefill candidate's capability."""
    decode = _decode_req(arch="gfx942", num_cus=304)
    for c in mla_candidates():
        if c.name.startswith("mla_prefill"):
            ok, _why = c.admits(decode)
            assert not ok, c.name


# ---------------------------------------------------------------------------
# Launch admission, sweep space, benchmark shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_launch_refuses_bad_sm_scale(arch, bad):
    with pytest.raises(ValueError, match="sm_scale"):
        D.check_launch(arch, 4096, 576, bad)
    D.check_launch(arch, 4096, 576, 0.0416)


@pytest.mark.parametrize(
    "stride,ok",
    [(576, True), (640, True), (584, True), (580, False), (568, False), (1, False)],
)
def test_launch_enforces_one_row_stride_alignment(stride, ok):
    if ok:
        D.check_launch("gfx942", 4096, stride, 0.05)
    else:
        with pytest.raises(ValueError, match="kv_row_stride"):
            D.check_launch("gfx942", 4096, stride, 0.05)


def test_launch_pool_extent_uses_the_real_stride():
    limit = 0x7FFF0000
    for stride in (576, 592, 640):
        rows = limit // (2 * stride)
        D.check_launch("gfx942", rows, stride)
        with pytest.raises(ValueError, match="32-bit"):
            D.check_launch("gfx942", rows + 1, stride)
        D.check_launch("gfx950", rows + 1, stride)  # 64-bit addressing


def test_grid_y_and_z_are_bounded():
    # B rows ride grid y of the main and the merge kernel: 65535 is the hardware limit.
    # (H=16 is not a shipped count, so the 32-bit query offsets do not bind first.)
    spec = MlaDecodeSpec(arch="gfx942", num_heads=16, waves=1)
    plan = mla_decode_plan("gfx942", 16, D.MAX_GRID_YZ, 16, 304, spec=spec)
    assert plan.main_grid[1] == D.MAX_GRID_YZ
    with pytest.raises(ValueError, match="65535"):
        mla_decode_plan("gfx942", 16, D.MAX_GRID_YZ + 1, 16, 304, spec=spec)


def test_runner_refuses_a_gfx942_pool_past_the_buffer_extent():
    """The host runner refuses before any device work (dispatch refuses the same pool: see above)."""
    from types import SimpleNamespace

    from builders.mla.mla_decode_runner import run_mla_decode

    big = SimpleNamespace(shape=(2_000_000, 576))  # 2.3 GB of bf16 rows
    q = SimpleNamespace(shape=(1, 64, 576))
    with pytest.raises(ValueError, match="32-bit"):
        run_mla_decode("gfx942", q, big, None, None, 0.05)


@pytest.mark.parametrize("arch,cus", [("gfx950", 256), ("gfx942", 304)])
@pytest.mark.parametrize("H", [64, 128])
def test_sweep_space_exposes_the_tested_knobs(arch, cus, H):
    from dispatch.mla import MLA_REGISTRY

    req = _decode_req(arch=arch, num_cus=cus, num_heads=H)
    cand = MLA_REGISTRY.get(f"mla_decode_fwd_{arch}")
    space = cand.sweep_space(req)
    assert space[0] == cand.select_spec(req)
    assert len(set(space)) == len(space) > 1
    # one entry per kernel: a knob that restates a default is not a second variant
    assert len({s.kernel_name() for s in space}) == len(space)
    assert {s.lazy_tau for s in space} >= {0.0, 32.0}
    if arch == "gfx942":
        assert {s.slots() for s in space} >= {2, 3}
    elif H == 128:
        assert {(s.heads_per_wave, s.waves) for s in space} >= {
            (16, 4),
            (32, 4),
            (16, 8),
        }


def test_lazy_tau_table_takes_a_per_head_count_entry(monkeypatch):
    monkeypatch.setitem(D.ARCH_LAZY_TAU, ("gfx950", 64), 8.0)
    assert D.lazy_tau_for("gfx950", 64) == 8.0
    assert D.default_decode_spec("gfx950", 64).lazy_tau == 8.0
    assert D.lazy_tau_for("gfx950", 16) == 0.0  # the arch default


@pytest.mark.parametrize("arch,cus", [("gfx950", 256), ("gfx942", 304)])
def test_benchmark_shapes_resolve_through_dispatch(arch, cus):
    import json
    from pathlib import Path

    from benchmarks.common.mla_shapes import load_mla_shapes
    from dispatch.mla import dispatch_mla

    path = (
        Path(__file__).resolve().parents[3]
        / "benchmarks"
        / arch
        / "attention"
        / "decode"
        / "mla_decode_absorbed_shapes.json"
    )
    assert not any(  # a shape file is a specification: no measured numbers in it
        "us" in k or "tb" in k.lower()
        for m in json.loads(path.read_text())["models"]
        for s in m["shapes"]
        for k in s
    )
    shapes = load_mla_shapes(path)  # the family's own loader reads the decode schema
    assert len(shapes) == 24
    assert {s.num_query_heads for s in shapes} == {64, 128}
    for sh in shapes:
        req = sh.to_request(
            arch=arch, op="mla_decode_fwd", absorbed_query=True, num_cus=cus
        )
        assert (req.d_nope, req.d_rope, req.d_v, req.page_block_size) == (
            512,
            64,
            512,
            1,
        )
        assert req.num_kv_blocks == sh.batch * sh.seqlen_k
        assert dispatch_mla(req).candidate.name == f"mla_decode_fwd_{arch}", sh.label


def test_kv_nt_rule_boundary_is_256_mib_of_kv_rows_on_gfx942_only():
    from dispatch.mla.decode_rule import KV_NT_POOL_BYTES, kv_nt

    row = 1152  # 576 bf16 elements per KV row
    # largest token count whose pool is below the threshold
    last_cached = (KV_NT_POOL_BYTES - 1) // row
    assert last_cached * row < KV_NT_POOL_BYTES <= (last_cached + 1) * row
    assert not kv_nt("gfx942", 1, last_cached)
    assert kv_nt("gfx942", 1, last_cached + 1)
    # the pool is B * max_len rows: the same row count split over batches sits on the same side
    assert not kv_nt("gfx942", 32, last_cached // 32)
    assert kv_nt("gfx942", 32, last_cached // 32 + 1)
    # other archs never enable it, however large the pool
    assert not kv_nt("gfx950", 32, 1 << 20)


@pytest.mark.parametrize("arch,cus", [("gfx942", 304), ("gfx950", 256)])
def test_bf16_partials_for_every_split_launch(arch, cus):
    from dispatch.mla.decode_rule import partial_dtype

    assert partial_dtype(arch, 2) == partial_dtype(arch, 243) == "bf16"
    assert partial_dtype(arch, 1) == "f32"  # direct: no partials
    for B, ctx in ((1, 512), (32, 8192)):
        plan = mla_decode_plan(arch, 128, B, ctx, cus)
        assert plan.num_splits > 1 and plan.spec.partial_dtype == "bf16"
        assert plan.workspace["part_o"] == plan.num_slots * 128 * 512 * 2
    direct = mla_decode_plan(arch, 64, 400, 4096, cus)
    assert not direct.merge and direct.spec.partial_dtype == "f32"
    # an explicit spec is honoured, f32 partials included
    f32 = D.default_decode_spec(arch, 128)
    plan = mla_decode_plan(arch, 128, 32, 8192, cus, spec=f32)
    assert plan.spec.partial_dtype == "f32"
    assert plan.workspace["part_o"] == plan.num_slots * 128 * 512 * 4


def test_kv_nt_only_for_large_gfx942_pools():
    # B * max_len * 1152 B >= 256 MiB: B32 ctx 8192 and B8 ctx 32768 stream the KV, smaller pools stay cached
    assert mla_decode_plan("gfx942", 128, 32, 8192, 304).spec.kv_nt
    assert mla_decode_plan("gfx942", 64, 8, 32768, 304).spec.kv_nt
    # two head groups (H128 B8: the narrow layout) read each KV tile twice through the cache
    two = mla_decode_plan("gfx942", 128, 8, 32768, 304, "split").spec
    assert two.head_groups() == 2 and not two.kv_nt
    assert not mla_decode_plan("gfx942", 128, 32, 2048, 304).spec.kv_nt
    assert not mla_decode_plan("gfx942", 128, 1, 32768, 304).spec.kv_nt
    assert not mla_decode_plan("gfx950", 128, 32, 32768, 256).spec.kv_nt
    big = mla_decode_plan("gfx942", 128, 32, 8192, 304).spec
    assert "_nt" in big.kernel_name()
    assert not mla_decode_plan(
        "gfx942", 128, 32, 8192, 304, spec=D.default_decode_spec("gfx942", 128)
    ).spec.kv_nt
