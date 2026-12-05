# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DeadlinePacer in helpers/schedule.py: deadline-first placement of VALU units
over a run of MFMA chunks (each chunk's share, deadlines, dependencies, the
first chunk a unit may go in, and trans units)."""

import pytest

from rocke.helpers.schedule import DeadlinePacer


def _pacer(n_chunks, units, fixed=None):
    """A DeadlinePacer over ``units`` = [(name, cost, dead, deps_by_name[, lo,
    trans])] whose emit functions log their names."""
    log, ids = [], {}
    pacer = DeadlinePacer(n_chunks, fixed)
    for name, cost, dead, deps, *rest in units:
        lo, trans = rest if rest else (0, False)
        ids[name] = pacer.add(
            cost,
            dead,
            [ids[d] for d in deps],
            lambda n=name: log.append(n),
            lo=lo,
            trans=trans,
        )
    return pacer, log


def test_deadline_pacer_fills_each_chunk_earliest_deadline_first():
    """Two chunks share 16 cycles: 8 each, the earlier deadline first."""
    pacer, log = _pacer(
        2,
        [
            ("late", 4, 1, []),
            ("early", 4, 0, []),
            ("mid", 4, 1, []),
            ("last", 4, 1, []),
        ],
    )
    assert pacer.fill(0) == [
        1,
        0,
    ]  # early (dead 0), then late (dead 1, lower id than mid)
    assert pacer.fill(1) == [2, 3]
    assert log == ["early", "late", "mid", "last"]


def test_deadline_pacer_places_units_at_their_deadline_past_the_budget():
    """A unit at its deadline goes in even past the chunk's share (20 / 4 = 5
    cycles here); a later unit then waits."""
    pacer, log = _pacer(4, [("later", 4, 3, []), ("due", 16, 0, [])])
    assert pacer.fill(0) == [1]
    assert pacer.fill(1) == [0]
    assert log == ["due", "later"]


def test_deadline_pacer_waits_for_dependencies_in_an_earlier_chunk():
    """A unit whose dependency was placed in this chunk waits for the next one."""
    pacer, log = _pacer(3, [("sub", 4, 2, []), ("exp", 4, 2, ["sub"])])
    assert pacer.fill(0) == [0]
    assert pacer.fill(1) == [1]
    assert log == ["sub", "exp"]


def test_deadline_pacer_takes_at_least_one_unit_per_chunk():
    """A chunk with a ready unit never stays empty, even past its share."""
    pacer, _ = _pacer(4, [("only", 40, 3, [])])
    assert pacer.fill(0) == [0]


def test_deadline_pacer_drains_leftovers_in_dependency_order():
    """Units no chunk took are emitted after the last chunk, dependencies first."""
    pacer, log = _pacer(1, [("a", 4, 0, []), ("b", 4, 0, ["a"]), ("c", 4, 0, ["b"])])
    pacer.fill(0)
    assert log == ["a"]
    pacer.drain("test units")
    assert log == ["a", "b", "c"]


def test_deadline_pacer_fixed_cycles_count_against_the_chunk_share():
    """A chunk's fixed cycles shrink its share: 16 unit + 8 fixed cycles over two
    chunks leave chunk 0 room for 4, so it takes one unit instead of two."""
    units = [(n, 4, 1, []) for n in ("a", "b", "c", "d")]
    pacer, _ = _pacer(2, units, fixed=[8, 0])
    assert pacer.fill(0) == [0]
    pacer, _ = _pacer(2, units)
    assert pacer.fill(0) == [0, 1]


def test_deadline_pacer_never_places_a_unit_before_its_first_chunk():
    """A unit with ``lo=1`` stays out of chunk 0 even though it is ready."""
    pacer, log = _pacer(2, [("late", 4, 1, [], 1, False), ("now", 4, 1, [])])
    assert pacer.fill(0) == [1]
    assert pacer.fill(1) == [0]
    assert log == ["now", "late"]


def test_deadline_pacer_fill_leaves_trans_units_to_fill_trans():
    """fill() never places a trans unit, even one at its deadline; fill_trans()
    places it and returns its cost."""
    pacer, log = _pacer(2, [("exp", 16, 0, [], 0, True), ("mul", 4, 1, [])])
    assert pacer.fill(0) == [1]
    assert pacer.fill_trans(0) == 16
    assert log == ["mul", "exp"]


def test_deadline_pacer_fill_trans_takes_the_earliest_deadline_or_waits():
    """fill_trans() places the earliest-deadline trans unit when the chunk has
    room; with no room and nothing due, it places nothing (returns 0)."""
    pacer, log = _pacer(
        4, [("exp_late", 16, 3, [], 0, True), ("exp_soon", 16, 1, [], 0, True)]
    )
    assert pacer.fill_trans(0) == 16  # share 32 / 4 = 8 >= half of 16
    assert log == ["exp_soon"]
    assert pacer.fill_trans(1) == 0  # share 16 / 3 < 8, and exp_late is not due
    assert pacer.trans_left() == 1


def test_deadline_pacer_fill_trans_places_a_unit_when_due():
    """A trans unit is due when more trans units are due by some deadline than
    later chunks ``allowed`` lets take one; it then goes in even with
    ``only_if_due``. Two exps due by chunk 1, chunk 1 excluded: chunk 0 takes one."""
    units = [("exp_a", 16, 1, [], 0, True), ("exp_b", 16, 1, [], 0, True)]
    pacer, log = _pacer(3, units)
    assert pacer.fill_trans(0, lambda k: k != 1, only_if_due=True) == 16
    assert log == ["exp_a"]


def test_deadline_pacer_only_if_due_skips_a_unit_that_fits_but_is_not_due():
    """With room in the chunk, fill_trans() places a not-yet-due trans unit unless
    ``only_if_due`` is set."""
    units = [("exp", 4, 3, [], 0, True), ("big", 40, 3, [])]
    pacer, _ = _pacer(4, units)
    assert pacer.fill_trans(0, only_if_due=True) == 0
    pacer, log = _pacer(4, units)
    assert pacer.fill_trans(0) == 4  # share 44 / 4 = 11 >= half of 4
    assert log == ["exp"]


def test_deadline_pacer_trans_unit_waits_for_dependencies_in_an_earlier_chunk():
    """A trans unit whose input is placed in this chunk goes in the next one."""
    pacer, log = _pacer(2, [("sub", 4, 1, []), ("exp", 16, 1, ["sub"], 0, True)])
    assert pacer.fill_trans(0) == 0
    assert pacer.fill(0) == [0]
    assert pacer.fill_trans(0) == 0
    assert pacer.fill_trans(1) == 16
    assert log == ["sub", "exp"]


def test_deadline_pacer_placed_trans_cycles_shrink_the_chunk_share():
    """A trans unit placed in a chunk counts as fixed cycles for that chunk's
    fill(): after a 16-cycle exp in chunk 0 it takes only its one minimum unit."""
    units = [("exp", 16, 0, [], 0, True)] + [(n, 4, 1, []) for n in ("a", "b", "c")]
    pacer, _ = _pacer(2, units)
    assert pacer.fill_trans(0) == 16
    assert pacer.fill(0) == [1]
    pacer, _ = _pacer(2, units[1:])
    assert pacer.fill(0) == [0, 1]


def test_deadline_pacer_drain_emits_unplaced_trans_units():
    """drain() emits trans units no chunk took, and trans_left() counts them."""
    pacer, log = _pacer(
        1, [("exp_a", 16, 0, [], 0, True), ("exp_b", 16, 0, [], 0, True)]
    )
    assert pacer.trans_left() == 2
    assert pacer.fill_trans(0) == 16
    assert pacer.trans_left() == 1
    pacer.drain("test units")
    assert pacer.trans_left() == 0
    assert log == ["exp_a", "exp_b"]


def test_deadline_pacer_places_a_due_unit_after_a_placed_one():
    """A unit at its deadline goes in even when the chunk already holds a unit and
    its cost overflows the share (20 / 4 = 5 cycles here): both are due in chunk 0."""
    pacer, log = _pacer(4, [("small", 4, 0, []), ("big", 16, 0, [])])
    assert pacer.fill(0) == [0, 1]
    assert log == ["small", "big"]


def test_deadline_pacer_drain_raises_on_a_dependency_cycle():
    """drain() raises, naming the units, when a dependency cycle leaves them unplaced."""
    pacer = DeadlinePacer(1)
    pacer.add(4, 0, [1], lambda: None)  # depends on the next unit
    pacer.add(4, 0, [0], lambda: None)
    with pytest.raises(AssertionError, match="unscheduled cycle units"):
        pacer.drain("cycle units")
