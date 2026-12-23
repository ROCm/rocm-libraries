# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU properties of the MLA decode route rule and the route-streamk workgroup count.

``choose_route`` picks route split or streamk per launch from measured sweeps; ``stream_workgroups`` gives the
persistent workgroup count ``P``. The tests pin the documented regimes (what the rule is for), the structural
properties the plan relies on (``P`` within one resident wave and the tile count, monotone in the launch size),
and the wiring: ``mla_decode_plan(route="auto")`` follows the rule, the decode candidate serves either route and
its sweep space lists the spec variants of both.
"""

from __future__ import annotations

import dataclasses

import pytest

from dispatch.mla import MLA_REGISTRY, MLARequest, mla_decode_plan
from dispatch.mla import decode as D
from dispatch.mla import decode_rule as R

ARCHS = ("gfx942", "gfx950")
CUS = {"gfx942": 304, "gfx950": 256}
BN = {"gfx942": 16, "gfx950": 32}


def _p(arch, B, L, HG=1, mean=None, cus=None):
    return R.stream_workgroups(
        arch, B, HG, L, BN[arch], cus or CUS[arch], mean_len=mean
    )


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("HG", [1, 2])
def test_stream_workgroups_stay_within_one_wave_and_the_tiles(arch, HG):
    for B in (1, 3, 8, 32, 400):
        for L in (1, 16, 17, 512, 8192, 32768):
            P = _p(arch, B, L, HG)
            tiles = B * -(-L // BN[arch])
            assert 1 <= P <= min(tiles, CUS[arch] // HG), (B, L, P)


@pytest.mark.parametrize("arch", ARCHS)
def test_stream_workgroups_grow_with_the_launch(arch):
    for B in (1, 8, 32):
        ps = [_p(arch, B, L) for L in (16, 128, 512, 2048, 8192, 32768, 131072)]
        assert ps == sorted(ps), (B, ps)
    for L in (512, 8192):
        ps = [_p(arch, B, L) for B in (1, 2, 4, 8, 16, 32, 64)]
        assert ps == sorted(ps), (L, ps)


@pytest.mark.parametrize("arch", ARCHS)
def test_stream_workgroups_follow_sqrt_of_the_tiles_below_the_wave(arch):
    # four times the tiles doubles P (+-1 for rounding) while neither cap is reached
    a, b = _p(arch, 1, 4096), _p(arch, 1, 16384)
    assert a < CUS[arch] // 2 and abs(b - 2 * a) <= 1, (a, b)


@pytest.mark.parametrize("arch", ARCHS)
def test_stream_workgroups_read_the_mean_length(arch):
    # ragged rows carry fewer tiles: P never exceeds the uniform launch's and shrinks with the mean
    full = _p(arch, 8, 4096)
    ragged = _p(arch, 8, 4096, mean=1024)
    assert 1 <= ragged < full
    assert _p(arch, 8, 4096, mean=10**9) == full  # a mean above max_len is clamped


@pytest.mark.parametrize(
    "arch,H,B,L,mean,want",
    [
        # small launches: route split, whatever the raggedness
        ("gfx950", 128, 1, 512, None, "split"),
        ("gfx942", 64, 8, 2048, 512, "split"),
        ("gfx950", 128, 32, 2048, 600, "split"),
        # uniform rows: route split ...
        ("gfx950", 128, 32, 32768, None, "split"),
        ("gfx950", 64, 8, 32768, None, "split"),
        ("gfx942", 64, 8, 32768, None, "split"),
        ("gfx942", 128, 32, 32768, None, "split"),
        ("gfx942", 128, 1, 32768, None, "split"),
        # ... except gfx942 H=128 where the split grid takes the narrow layout at a large launch
        ("gfx942", 128, 8, 32768, None, "streamk"),
        # ragged rows in a large launch: route streamk
        ("gfx950", 128, 32, 32768, 0.65 * 32768, "streamk"),
        ("gfx950", 64, 32, 32768, 0.65 * 32768, "streamk"),
        ("gfx942", 64, 32, 32768, 0.65 * 32768, "streamk"),
        ("gfx942", 128, 32, 32768, 0.65 * 32768, "streamk"),
        # the ragged ratio boundary
        ("gfx950", 64, 32, 32768, 0.75 * 32768, "streamk"),
        ("gfx950", 64, 32, 32768, 0.8 * 32768, "split"),
        # a mean above the max is uniform
        ("gfx950", 64, 32, 32768, 10**9, "split"),
    ],
)
def test_choose_route_documented_regimes(arch, H, B, L, mean, want):
    assert R.choose_route(arch, H, B, L, CUS[arch], mean_len=mean) == want


def test_choose_route_token_threshold():
    # exactly STREAM_MIN_TOKENS ragged tokens streams, one token fewer does not
    L = 4096
    mean = 0.5 * L
    n = int(
        R.STREAM_MIN_TOKENS["gfx950"] / mean
    )  # n rows of mean 0.5 L hold n * mean tokens
    assert n * mean == R.STREAM_MIN_TOKENS["gfx950"]
    assert R.choose_route("gfx950", 64, n, L, 256, mean_len=mean) == "streamk"
    assert R.choose_route("gfx950", 64, n - 1, L, 256, mean_len=mean) == "split"


@pytest.mark.parametrize("arch", ARCHS)
def test_auto_plan_follows_the_rule(arch):
    cus = CUS[arch]
    for H in (64, 128):
        for B, L, mean in (
            (1, 512, None),
            (8, 32768, None),
            (32, 32768, 0.6 * 32768),
            (32, 2048, 800),
        ):
            want = R.choose_route(arch, H, B, L, cus, mean_len=mean)
            plan = mla_decode_plan(arch, H, B, L, cus, mean_len=mean)
            assert plan.route == plan.spec.route == want
            assert (
                mla_decode_plan(arch, H, B, L, cus, "auto", mean_len=mean).route == want
            )
            # an explicit route is honoured either way
            for route in ("split", "streamk"):
                assert (
                    mla_decode_plan(arch, H, B, L, cus, route, mean_len=mean).route
                    == route
                )


def test_auto_plan_takes_the_route_of_a_given_spec():
    spec = D.default_decode_spec("gfx950", 64, "streamk")
    plan = mla_decode_plan("gfx950", 64, 8, 2048, 256, spec=spec)
    assert plan.route == "streamk" and plan.spec == spec
    assert plan.main_grid == (1, plan.num_splits, 1)
    spec = D.default_decode_spec("gfx950", 64, "split")
    assert (
        mla_decode_plan(
            "gfx950", 64, 32, 32768, 256, spec=spec, mean_len=0.5 * 32768
        ).route
        == "split"
    )


def test_streamk_plan_grid_workspace_and_merge():
    plan = mla_decode_plan(
        "gfx942", 64, 32, 32768, 304, "streamk", mean_len=0.65 * 32768
    )
    P = plan.num_splits
    assert plan.main_grid == (plan.spec.head_groups(), P, 1)
    assert plan.num_slots == 2 * P and plan.merge
    # the plan stores bf16 partials on every merged launch, whatever the route
    assert plan.spec.partial_dtype == "bf16"
    assert plan.workspace["part_o"] == 2 * P * 64 * 512 * 2
    assert plan.merge_grid == (64, 32, 2)
    pinned = mla_decode_plan(
        "gfx942",
        64,
        32,
        32768,
        304,
        "streamk",
        spec=dataclasses.replace(plan.spec, partial_dtype="f32"),
        mean_len=0.65 * 32768,
    )
    assert pinned.workspace["part_o"] == 2 * pinned.num_splits * 64 * 512 * 4
    # one persistent workgroup per head group needs no merge
    one = mla_decode_plan("gfx942", 64, 1, 16, 304, "streamk")
    assert one.num_splits == 1 and not one.merge and one.num_slots == 2


def test_streamk_layout_follows_the_tile_count():
    # H=128 route streamk: the narrow layout (two head groups) while the launch is dominated by fixed time
    small = mla_decode_plan("gfx950", 128, 1, 2048, 256, "streamk")
    assert (small.spec.heads_per_wave, small.spec.waves, small.spec.head_groups()) == (
        16,
        4,
        2,
    )
    big = mla_decode_plan("gfx950", 128, 32, 32768, 256, "streamk")
    assert (big.spec.heads_per_wave, big.spec.waves, big.spec.head_groups()) == (
        16,
        8,
        1,
    )
    assert (
        mla_decode_plan("gfx942", 128, 32, 32768, 304, "streamk").spec.heads_per_wave
        == 32
    )


def test_kv_nt_applies_to_both_routes():
    for route in ("split", "streamk"):
        assert mla_decode_plan("gfx942", 128, 32, 8192, 304, route).spec.kv_nt
        assert not mla_decode_plan("gfx942", 128, 32, 2048, 304, route).spec.kv_nt
        assert not mla_decode_plan("gfx950", 128, 32, 8192, 256, route).spec.kv_nt


def _req(arch, H=64, B=32, L=32768, rows=None):
    return MLARequest(
        num_heads=H,
        total_q=B,
        num_seqs=B,
        max_seqlen_k=L,
        arch=arch,
        d_nope=512,
        d_rope=64,
        d_v=512,
        kv_lora_rank=512,
        page_block_size=1,
        num_cus=CUS[arch],
        num_kv_blocks=B * L if rows is None else rows,
        op="mla_decode_fwd",
        absorbed_query=True,
    )


def test_request_mean_len():
    assert D.request_mean_len(_req("gfx950", B=8, L=4096)) == 4096
    assert D.request_mean_len(_req("gfx950", B=8, L=4096, rows=8 * 1024)) == 1024
    assert (
        D.request_mean_len(_req("gfx950", B=8, L=4096, rows=8 * 4096 * 4)) == 4096
    )  # a larger pool: uniform
    assert D.request_mean_len(_req("gfx950", B=8, L=4096, rows=0)) is None


@pytest.mark.parametrize("arch", ARCHS)
def test_decode_candidate_serves_both_routes(arch):
    cand = MLA_REGISTRY.get(f"mla_decode_fwd_{arch}")
    uniform = _req(arch, B=8, L=2048)
    ragged = _req(arch, B=32, L=32768, rows=int(32 * 32768 * 0.6))
    for req, route in ((uniform, "split"), (ragged, "streamk")):
        assert cand.admits(req)[0]
        spec = cand.select_spec(req)
        assert spec.route == route
        plan = mla_decode_plan(
            arch,
            req.num_heads,
            req.num_seqs,
            req.max_seqlen_k,
            req.num_cus,
            mean_len=D.request_mean_len(req),
        )
        assert cand.grid(spec, req) == plan.main_grid
        assert cand.build is not None
    # the sweep space lists both routes, the shipped spec first, and every entry has a grid
    for req in (uniform, ragged):
        space = cand.sweep_space(req)
        assert space[0] == cand.select_spec(req)
        assert {s.route for s in space} == {"split", "streamk"}
        assert len(set(space)) == len(space)
        for sp in space:
            g = cand.grid(sp, req)
            assert g[0] == sp.head_groups()
            assert g[1:] == ((req.num_seqs, g[2]) if sp.route == "split" else (g[1], 1))


@pytest.mark.parametrize("arch", ARCHS)
def test_decode_candidate_names_are_route_neutral(arch):
    cand = MLA_REGISTRY.get(f"mla_decode_fwd_{arch}")
    assert cand.algorithm == "mla_decode" and not cand.opt_in
    assert {
        c.name for c in MLA_REGISTRY.candidates() if c.name.startswith("mla_decode")
    } == {
        "mla_decode_fwd_gfx942",
        "mla_decode_fwd_gfx950",
    }
