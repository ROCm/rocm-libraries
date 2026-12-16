################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################

"""The RLP permutation tables, against the order they are supposed to encode.

Everything the kernel emits for rotating-leader prefetch is driven by three
small tables -- the steady deltas, the opening advance and the starting slice
-- plus a rule for the one advance at the end of K that has to be shortened.
They are hand-derived constants, and a wrong entry does not fail to build: it
loads the right bytes in the wrong order and the error shows up as a silent
few-ULP drift, or at best a failed bitwise oracle hours later.

So this derives the leader-early order from its definition and checks the
tables reproduce it exactly, for every phase and for a range of K.  The
definition is the reference planner's (``planner/src/stages/rlp.cpp``): phase
``p`` issues the canonical order with every slice ``j == p (mod P)``, ``j >=
spacing``, moved ``spacing`` places earlier.
"""

import pytest

from tensilelite.Components.Subtile.SubtileRlp import (
    _DELTAS, _FIRST, _START, rlpShortStep,
)

PERIODS = sorted(_DELTAS)


def leaderEarly(period, spacing, phase, slices):
  """The issue order, straight from the definition."""
  seq = list(range(slices))
  for j in range(slices):
    if j % period == phase and j >= spacing:
      seq.remove(j)
      seq.insert(seq.index(j - spacing) if (j - spacing) in seq else 0, j)
  return seq


def fromTables(period, phase, slices):
  """The issue order the kernel's tables produce, shortened step included."""
  out = [_START[period][phase], _START[period][phase] + _FIRST[period][phase]]
  for step in range(slices - 2):
    delta = _DELTAS[period][(step - phase) % period]
    # Only the traversal's own last advance, not every step congruent to it.
    if step == slices - 3 and slices % period == phase:
      assert step % period == rlpShortStep(period, phase)
      delta -= 1
    out.append(out[-1] + delta)
  return out


@pytest.mark.parametrize("period", PERIODS)
def test_tables_have_one_entry_per_phase(period):
  assert len(_DELTAS[period]) == period
  assert len(_FIRST[period]) == period
  assert len(_START[period]) == period


@pytest.mark.parametrize("period", PERIODS)
def test_steady_deltas_advance_one_slice_per_step(period):
  # A full cycle has to cover exactly as many slices as it has steps, or the
  # traversal would not end where the canonical one does.
  assert sum(_DELTAS[period]) == period


@pytest.mark.parametrize("period", PERIODS)
@pytest.mark.parametrize("slices", range(8, 40))
def test_tables_reproduce_the_leader_early_order(period, slices):
  if slices % period:
    pytest.skip("K is always a whole number of periods (AssertSummationElementMultiple)")
  for phase in range(period):
    assert fromTables(period, phase, slices) == leaderEarly(period, 1, phase, slices), \
        "period %d phase %d, %d slices" % (period, phase, slices)


@pytest.mark.parametrize("period", PERIODS)
@pytest.mark.parametrize("slices", range(8, 40))
def test_order_is_a_permutation_of_the_canonical_one(period, slices):
  if slices % period:
    pytest.skip("K is always a whole number of periods (AssertSummationElementMultiple)")
  for phase in range(period):
    assert sorted(fromTables(period, phase, slices)) == list(range(slices))


@pytest.mark.parametrize("period", PERIODS)
def test_only_the_last_advance_is_ever_shortened(period):
  for slices in range(4 * period, 8 * period):
    for phase in range(period):
      real = leaderEarly(period, 1, phase, slices)
      deltas = [real[i + 1] - real[i] for i in range(slices - 1)]
      steady = [_FIRST[period][phase]] + [
          _DELTAS[period][(s - phase) % period] for s in range(slices - 2)]
      off = [i for i in range(slices - 1) if deltas[i] != steady[i]]
      assert off in ([], [slices - 2]), \
          "period %d phase %d, %d slices: corrections at %s" % (
              period, phase, slices, off)


@pytest.mark.parametrize("period", PERIODS)
def test_the_shortened_step_is_where_rlpShortStep_says(period):
  # The emitter cannot test the delta's value to find it: at P=4 two steps of
  # the period carry the same long delta and only one of them shortens.
  for slices in range(4 * period, 8 * period):
    for phase in range(period):
      real = leaderEarly(period, 1, phase, slices)
      deltas = [real[i + 1] - real[i] for i in range(slices - 1)]
      steady = [_FIRST[period][phase]] + [
          _DELTAS[period][(s - phase) % period] for s in range(slices - 2)]
      if deltas == steady:
        assert slices % period != phase
        continue
      assert slices % period == phase
      last = slices - 2
      assert (last - 1) % period == rlpShortStep(period, phase)
      assert steady[last] - deltas[last] == 1


@pytest.mark.parametrize("period", PERIODS)
def test_every_phase_is_a_leader_equally_often(period):
  # Condition 2: a slice is led by whichever phase issues it first, and no
  # phase may lead more than its share or the skew is not a rotation.
  slices = 8 * period
  firstAt = {}
  for phase in range(period):
    for pos, slc in enumerate(leaderEarly(period, 1, phase, slices)):
      if firstAt.get(slc, (1 << 30,))[0] > pos:
        firstAt[slc] = (pos, phase)
  leads = [0] * period
  for pos, phase in firstAt.values():
    leads[phase] += 1
  assert max(leads) - min(leads) <= period, leads
