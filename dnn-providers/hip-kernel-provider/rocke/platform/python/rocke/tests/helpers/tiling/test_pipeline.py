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
