# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests of the MLA decode route-streamk arithmetic: segment model, slot map, IR emitter build.

:func:`stream_segments` is the Python model of the per-workgroup segment walk and
:func:`stream_merge_slots` / :func:`stream_owner` the closed-form slot map the merge
kernel evaluates. Both are checked against brute-force definitions on random ragged
batches (empty rows, one-tile rows, more workgroups than tiles). The emitter's IR is
compared with the model on a device by ``test_mla_decode_streamk_numeric.py``.
"""

from __future__ import annotations

import random
import tempfile
from contextlib import ExitStack
from pathlib import Path

import pytest

from kernels.mla._mla_decode_common import (
    MlaDecodeSpec,
    emit_stream_segments,
    enter_route_work,
    leave_route_work,
    open_decode_kernel,
    stream_bounds,
    stream_index_extent_ok,
    stream_merge_slots,
    stream_owner,
    stream_segments,
    stream_tiles,
)


def _random_case(rng, bn):
    B = rng.randint(1, 40)
    lens = [
        rng.choice(
            [0, 0, 1, bn - 1, bn, bn + 1, rng.randint(0, 6 * bn), rng.randint(0, 4000)]
        )
        for _ in range(B)
    ]
    total = sum(stream_tiles(lens, bn))
    P = rng.choice([1, 2, 3, 7, 16, 64, 300, max(1, total), total + 5])
    return lens, P


@pytest.mark.parametrize("bn", [16, 32])
def test_owner_matches_the_definition(bn):
    rng = random.Random(bn)
    for _ in range(200):
        total = rng.randint(1, 3000)
        P = rng.randint(1, 400)
        owners = {}
        for p in range(P):
            g0, g1 = stream_bounds(p, total, P)
            for x in range(g0, g1):
                owners[x] = p
        assert sorted(owners) == list(range(total))  # the ranges partition [0, T)
        for x in range(0, total, max(1, total // 97)):
            assert stream_owner(x, total, P) == owners[x], (x, total, P)
        assert stream_owner(total - 1, total, P) == owners[total - 1]


@pytest.mark.parametrize("bn", [16, 32])
def test_segments_partition_every_row(bn):
    rng = random.Random(100 + bn)
    for _ in range(250):
        lens, P = _random_case(rng, bn)
        segs = stream_segments(lens, P, bn)
        assert len(segs) == P
        per_row = {b: [] for b in range(len(lens))}
        for wg, row in enumerate(segs):
            seen = set()
            kinds = []
            for s in row:
                assert s.len_b == lens[s.batch]
                assert 0 <= s.t0 <= s.t1 <= s.len_b
                # batch rows ascend inside a workgroup
                assert s.batch not in seen
                seen.add(s.batch)
                per_row[s.batch].append((wg, s))
                if not s.direct:
                    kinds.append(s.slot)
                    assert s.slot in (2 * wg, 2 * wg + 1)
            # no two partials of one workgroup share a slot, at most two partials
            assert len(kinds) == len(set(kinds)) <= 2
        for b, n in enumerate(lens):
            parts = per_row[b]
            assert parts, f"row {b} (len {n}) has no segment"
            if n == 0:
                assert len(parts) == 1 and parts[0][1].direct and parts[0][1].t1 == 0
                continue
            # contiguous cover of [0, n) in workgroup order, token ranges aligned to tiles
            pos = 0
            for _wg, s in parts:
                assert s.t0 == pos and s.t0 % bn == 0 and s.t1 > s.t0
                pos = s.t1
            assert pos == n
            directs = [s for _wg, s in parts if s.direct]
            if len(parts) == 1:
                assert directs and parts[0][1].t0 == 0 and parts[0][1].t1 == n
            else:
                assert not directs
                assert len({s.slot for _wg, s in parts}) == len(parts)


@pytest.mark.parametrize("bn", [16, 32])
def test_merge_slot_map_equals_brute_force(bn):
    """The closed-form slot map equals the partial slots read off the walk, in token order."""
    rng = random.Random(7 + bn)
    for _ in range(300):
        lens, P = _random_case(rng, bn)
        brute: dict[int, list[int]] = {}
        for wg, row in enumerate(stream_segments(lens, P, bn)):
            for s in row:
                if not s.direct:
                    brute.setdefault(s.batch, []).append((s.t0, s.slot))
        want = {b: [slot for _t0, slot in sorted(v)] for b, v in brute.items()}
        assert stream_merge_slots(lens, P, bn) == want
        slots = [x for v in want.values() for x in v]
        assert len(slots) == len(set(slots)) and all(0 <= x < 2 * P for x in slots)


def test_edge_cases():
    assert stream_segments([0], 1, 16)[0][
        0
    ].direct  # all rows empty: the last workgroup writes them
    assert stream_segments([0, 0], 3, 16) == [[], [], stream_segments([0, 0], 3, 16)[2]]
    assert [s.batch for s in stream_segments([0, 0], 3, 16)[2]] == [0, 1]
    # one row of 4 tiles over 2 workgroups: head fragment (slot 1) and continuation (slot 2)
    segs = stream_segments([64], 2, 16)
    assert [(s.t0, s.t1, s.slot, s.direct) for s in segs[0]] == [(0, 32, 1, False)]
    assert [(s.t0, s.t1, s.slot, s.direct) for s in segs[1]] == [(32, 64, 2, False)]
    assert stream_merge_slots([64], 2, 16) == {0: [1, 2]}
    # more workgroups than tiles: the extra ones are empty
    segs = stream_segments([16, 16], 5, 16)
    assert sum(1 for row in segs if row) == 2 and not stream_merge_slots(
        [16, 16], 5, 16
    )
    # a short row ends in the middle of a tile: t1 is clamped to the row length
    assert stream_segments([20], 1, 16)[0][0].t1 == 20
    # whole rows stay direct while a straddling row is split
    assert stream_merge_slots([16, 48, 16], 2, 16) == {1: [1, 2]}


def test_extent_check():
    assert stream_index_extent_ok(65536, 304)
    assert not stream_index_extent_ok(1 << 24, 304)
    assert stream_index_extent_ok(0, 5)


def test_split_spec_refuses_stream_emitter():
    spec = MlaDecodeSpec(arch="gfx950", num_heads=128)
    b, p = open_decode_kernel(spec)
    with pytest.raises(ValueError):
        with emit_stream_segments(b, p, spec, b.block_id_y()):
            pass


def stream_probe_kernel(spec, max_rows):
    """Kernel recording every segment its workgroups visit: ``out[(wg * max_rows + batch) * 8 + i]``.

    Fields: t0, t1, len, slot, direct, kv_row0, visited(1). Shared with the GPU test.
    """
    b, p = open_decode_kernel(spec)
    wg = b.block_id_y()
    with emit_stream_segments(b, p, spec, wg) as seg:
        one, zero = b.const_f32(1.0), b.const_f32(0.0)
        vals = [
            b.sitofp_f32(seg.t0),
            b.sitofp_f32(seg.t1),
            b.sitofp_f32(seg.len_b),
            b.sitofp_f32(seg.slot),
            b.select(seg.direct, one, zero),
            b.sitofp_f32(seg.kv_row0),
            one,
        ]
        base = b.mul(b.add(b.mul(wg, b.const_i32(max_rows)), seg.batch), b.const_i32(8))
        for i, v in enumerate(vals):
            b.global_store(p.part_lse, b.add(base, b.const_i32(i)), v, align=4)
    return b.kernel


@pytest.mark.parametrize("route", ["split", "streamk"])
def test_enter_route_work_hands_the_body_one_work_description(route):
    """Both routes give the body the same fields (``batch`` included); only streamk opens a walk scope,
    which ``leave_route_work`` closes (a body emitted after it is outside the segment loop).
    """
    spec = MlaDecodeSpec(arch="gfx950", num_heads=64, route=route)
    b, p = open_decode_kernel(spec)
    scope = ExitStack()
    w = enter_route_work(b, p, spec, scope)
    for f in ("batch", "kv_row0", "t0", "t1", "len_b", "slot", "direct"):
        assert getattr(w, f) is not None
    b.global_store(p.part_lse, b.const_i32(0), b.sitofp_f32(w.t1), align=4)
    leave_route_work(b, spec, scope)
    # the scope is closed: a second close is a no-op and the kernel is still emittable
    b.global_store(p.lse, b.const_i32(0), b.const_f32(0.0), align=4)


def _shipped_specs():
    """The streamk specs the plan ships: every one ``mla_decode_plan`` picks over the benchmark grid
    (uniform and ragged launches, small and large pools: kv_nt, bf16 partials), and the default
    wide and narrow layouts."""
    from dispatch.mla.decode import default_decode_spec, mla_decode_plan

    seen = {}
    for arch in ("gfx942", "gfx950"):
        for H in (64, 128):
            for spec in (
                default_decode_spec(arch, H, "streamk"),
                default_decode_spec(arch, H, "streamk", narrow=H % 128 == 0),
            ):
                seen[spec.kernel_name()] = spec
            for B in (1, 8, 32, 100, 400):
                for L in (512, 8192, 32768):
                    for ratio in (None, 0.25):
                        plan = mla_decode_plan(
                            arch,
                            H,
                            B,
                            L,
                            0,
                            mean_len=None if ratio is None else ratio * L,
                        )
                        if plan.route == "streamk":
                            seen[plan.spec.kernel_name()] = plan.spec
    return [seen[name] for name in sorted(seen)]


@pytest.mark.parametrize("spec", _shipped_specs(), ids=lambda s: s.kernel_name())
def test_streamk_main_kernel_resources_match_the_split_kernel(spec):
    """The persistent loop must not cost the body its register budget: no scratch and no spill (a spill is
    what an un-pinned lane index gives, see ``pinned_lane``), the same LDS and the same workgroup size as
    the route-split kernel of the same layout."""
    import dataclasses
    import importlib

    from rocke.analysis.isa import analyze_hsaco
    from rocke.tests.comgr import compile_kernel_or_skip

    mod = importlib.import_module(f"kernels.mla.mla_decode_{spec.arch}")
    build = getattr(mod, f"build_mla_decode_fwd_{spec.arch}")
    res = {}
    for route in ("split", "streamk"):
        art = compile_kernel_or_skip(
            build(dataclasses.replace(spec, route=route)), arch=spec.arch
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "k.hsaco"
            path.write_bytes(bytes(art.hsaco))
            try:
                res[route] = analyze_hsaco(path).resources
            except (FileNotFoundError, RuntimeError) as exc:  # pragma: no cover
                pytest.skip(f"HSACO introspection unavailable: {exc}")
    sk, sp = res["streamk"], res["split"]
    assert sk.scratch_bytes == 0
    assert sk.raw.get("vgpr_spill_count", 0) == 0
    assert sk.lds_bytes == sp.lds_bytes
    assert sk.max_flat_workgroup_size == sp.max_flat_workgroup_size == spec.threads()
    # one workgroup per CU on gfx942 (the whole unified file), 512 / waves-per-SIMD on gfx950
    assert sk.vgpr_count <= 512 // max(1, spec.waves // 4)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_stream_emitter_builds_and_lowers(arch):
    from rocke.helpers.compile import compile_kernel

    spec = MlaDecodeSpec(arch=arch, num_heads=128, route="streamk")
    art = compile_kernel(
        stream_probe_kernel(spec, 64), arch=arch, capture_ir_text=False
    )
    assert art.hsaco_bytes > 0 and f"@{spec.kernel_name()}" in art.llvm_text
