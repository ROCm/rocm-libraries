# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.pipeline`: placement of groups in the MFMA stream. CPU only."""

from __future__ import annotations

import pytest

from rocke.tiling.pipeline import Placement, SlabPipeline, spread_slots


class Rec:
    """Records fences and barriers; the groups record their own names in `log`."""

    def __init__(self, log):
        self.log = log

    def sched_barrier(self, mask):
        self.log.append("F")

    def sync_lds_only(self):
        self.log.append("B")


def stream(log, n, tag="m"):
    return [lambda i=i: log.append(f"{tag}{i}") for i in range(n)]


def group(log, name):
    return lambda: log.append(name)


def test_spread_slots_matches_the_hand_written_rule():
    # the control's `spread`: step = max(1, (last - first) // len(others)); slot = min(first + j * step, n - 1)
    assert spread_slots(10, 4, 2, 9) == {2: [0], 3: [1], 4: [2], 5: [3]}
    assert spread_slots(4, 6, 0, 3) == {0: [0], 1: [1], 2: [2], 3: [3, 4, 5]}
    assert spread_slots(5, 0, 0, 3) == {}


def test_phase_a_places_loads_then_reads_with_fences():
    log = []
    pipe = SlabPipeline(Rec(log), Placement(ld_span=0.5))
    pipe.phase_a(
        stream(log, 16), [group(log, "L0"), group(log, "L1")], [group(log, "R0")]
    )
    # span = max(2, int(16 * 0.5)) = 8, step 4: loads after m0 and m4; first = 5: the read after m5
    assert log == ["m0", "F", "L0", "F"] + [
        "m1",
        "m2",
        "m3",
        "m4",
        "F",
        "L1",
        "F",
        "m5",
        "F",
        "R0",
        "F",
    ] + [f"m{i}" for i in range(6, 16)]


def test_phase_b1_returns_the_rest_and_places_the_writes():
    log = []
    pipe = SlabPipeline(Rec(log), Placement(dsw_at=1, split=4))
    rest = pipe.phase_b1(stream(log, 8), [group(log, "W0"), group(log, "W1")])
    assert len(rest) == 4
    assert log.index("W0") < log.index(
        "m3"
    )  # the writes sit inside the first four MFMAs
    assert [log.count(f"m{i}") for i in range(4)] == [1, 1, 1, 1]
    assert "m4" not in log


def test_default_split_is_five_eighths():
    log = []
    rest = SlabPipeline(Rec(log)).phase_b1(stream(log, 16), [])
    assert len(rest) == 6


def test_barrier_has_a_fence_on_each_side_and_none_without_fences():
    log = []
    SlabPipeline(Rec(log)).barrier()
    assert log == ["F", "B", "F"]
    log.clear()
    SlabPipeline(Rec(log), Placement(fence=False)).barrier()
    assert log == ["B"]


def test_a_trip_runs_every_group_once():
    log = []
    pipe = SlabPipeline(Rec(log), Placement(ld_span=0.9))
    loads = [group(log, f"L{i}") for i in range(6)]
    parts = pipe.split_loads(loads, 1)
    assert [len(p) for p in parts] == [6]
    pipe.phase_a(stream(log, 32), parts[0], [group(log, f"R{i}") for i in range(3)])
    pipe.barrier()
    rest = pipe.phase_b1(stream(log, 32, "n"), [group(log, f"W{i}") for i in range(6)])
    pipe.barrier()
    pipe.phase_b2(rest, [group(log, f"S{i}") for i in range(3)])
    for name in (
        [f"L{i}" for i in range(6)]
        + [f"R{i}" for i in range(3)]
        + [f"W{i}" for i in range(6)]
        + [f"S{i}" for i in range(3)]
    ):
        assert log.count(name) == 1, name
    assert [log.count(f"n{i}") for i in range(32)] == [1] * 32


def test_placement_is_checked():
    with pytest.raises(ValueError):
        Placement(ld_span=1.5)
    with pytest.raises(ValueError):
        Placement(dsw_at=-1)


def test_split_loads_over_several_streams_matches_the_control():
    # the control: per_stream = ceil(len / n_a); stream h takes loads[h * per : (h + 1) * per]
    pipe = SlabPipeline(Rec([]))
    loads = list(range(10))
    assert pipe.split_loads(loads, 3) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert pipe.split_loads(list(range(4)), 3) == [[0, 1], [2, 3], []]
    assert pipe.split_loads([], 3) == [[], [], []]


# -- TwoSlotPipeline (gfx942 K32) -----------------------------------------------------------------
from rocke.tiling.pipeline import TwoSlotPipeline, TwoSlotPlacement  # noqa: E402


class Rec2(Rec):
    def s_setprio(self, level):
        self.log.append(f"P{level}")


def test_two_slot_simple_trip_order():
    log = []
    pipe = TwoSlotPipeline(Rec2(log), TwoSlotPlacement(prio=1))
    pipe.simple_trip(
        [group(log, "L0")],
        lambda: [group(log, "R0"), group(log, "R1")],
        lambda: stream(log, 2),
        lambda: [group(log, "W0")],
    )
    assert log == ["L0", "F", "R0", "R1", "P1", "m0", "m1", "P0", "F", "W0", "B"]
    log.clear()
    TwoSlotPipeline(Rec2(log), TwoSlotPlacement(fence=False)).simple_trip(
        [], lambda: [], lambda: stream(log, 1), lambda: []
    )
    assert log == ["m0", "B"]


def test_two_slot_pipe_trip_matches_the_control_spread():
    # the control: writes over half 0 from MFMA 1 to max(2, n // 2), fence, barrier, fence,
    # reads over half 1 from MFMA 0 to max(1, n - 4); a fence on each side of every placed op.
    log = []
    pipe = TwoSlotPipeline(Rec2(log), TwoSlotPlacement("pipe", fence=False))
    pipe.pipe_trip(
        [group(log, "L0")],
        lambda: (stream(log, 8, "h"), stream(log, 8, "k")),
        lambda: [group(log, "W0"), group(log, "W1")],
        lambda: [group(log, "R0"), group(log, "R1")],
    )
    # writes: step = max(1, (4 - 1) // 2) = 1 -> after h1, h2; reads: step (4 - 0) // 2 = 2 -> k0, k2
    assert log == (
        ["L0", "F", "h0", "h1", "F", "W0", "F", "h2", "F", "W1", "F"]
        + [f"h{i}" for i in range(3, 8)]
        + ["F", "B", "F", "k0", "F", "R0", "F", "k1", "k2", "F", "R1", "F"]
        + [f"k{i}" for i in range(3, 8)]
    )


def test_two_slot_slots_and_lookahead():
    from rocke.tiling.lds_conflict import NumBuilder

    class N(NumBuilder):
        def sub(self, a, b):
            return a - b

        def smin(self, a, b):
            return min(a, b)

    from rocke.tiling.pipeline import KLoop

    loop = KLoop(N(0), 1024, 32)  # last slab at K 992
    for depth in (1, 2):
        pipe = TwoSlotPipeline(N(0), TwoSlotPlacement("pipe", depth=depth))
        assert pipe.slots(96, 32) == (1, 0)
        assert pipe.lookahead == depth + 1
        assert pipe.ahead(0, loop) == (depth + 1) * 32
        assert pipe.ahead(990, loop) == 992
        assert pipe.prologue_ahead(loop) == [32 * (d + 1) for d in range(depth)]
    assert TwoSlotPipeline(N(0)).ahead(64, loop) == 96


def test_two_slot_placement_is_checked():
    with pytest.raises(ValueError):
        TwoSlotPlacement("ring")
    with pytest.raises(ValueError):
        TwoSlotPlacement("simple", depth=2)
    with pytest.raises(ValueError):
        TwoSlotPlacement(prio=4)
    with pytest.raises(ValueError, match="pipe_trip"):
        TwoSlotPipeline(Rec2([])).pipe_trip([], lambda: ([], []), list, list)
