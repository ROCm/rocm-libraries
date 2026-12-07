# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDS line planes for a canonical (K-contiguous) fp6 operand.

A K step of fp6 is 96 B per row, which straddles 128 B cache lines, so loading
K steps one at a time requests most lines twice.  When DepthU is a multiple of
512, a row's DepthU is a whole number of lines, and the operand is instead
loaded and kept in LDS as line planes: plane p holds bytes [128p, 128p + 128)
of every row's DepthU, so each load fetches whole lines.  K step k reads bytes
[96k, 96k + 96), from plane 4k/3 or straddling into the next.

Within a plane, each 8-row group is 1 KB filled by one 64-lane load, stored
16 B unit-major: the unit u of row rr is at (u * 8 + rr) * 16.  Odd groups
store their units in u ^ 1 order, which puts the 16 rows of an MFMA read on
distinct banks.

An MFMA lane l reads row r = l % 16 and K group q = l / 16 of a K step, 24 B
as three b64.  Its address is not linear in (r, q, k), so it lives in a
per-lane register; (K step, b64) reads whose addresses differ by a
lane-uniform amount share one through the ds_read immediate.
"""

from typing import Dict, List, Tuple

LINE_BYTES = 128
UNIT_BYTES = 16
GROUP_ROWS = 8
GROUP_BYTES = GROUP_ROWS * LINE_BYTES
KSTEP_BYTES = 96
OPERAND_READS = 3
READ_BYTES = 8
MFMA_ROWS = 16
# K-step slots of the operand paired with line planes: one being read, one
# being refilled.
K_RING_SLOTS = 2


def planeKRange(plane: int) -> Tuple[int, int]:
  """K steps [start, end) that read plane `plane`."""
  first = plane * LINE_BYTES // KSTEP_BYTES
  last = (plane * LINE_BYTES + LINE_BYTES - 1) // KSTEP_BYTES
  return first, last + 1


def unitSwizzle(group: int) -> int:
  """XOR applied to a 16 B unit index in 8-row group `group` of a plane."""
  return group & 1


def laneAddress(k: int, c: int, lane: int, planeBytes: int) -> int:
  """LDS byte (from the plane image start) of lane `lane`'s b64 read c of K step k."""
  r, q = lane % MFMA_ROWS, lane // MFMA_ROWS
  o = KSTEP_BYTES * k + 24 * q + READ_BYTES * c
  plane, w = o // LINE_BYTES, o % LINE_BYTES
  group, rr = r // GROUP_ROWS, r % GROUP_ROWS
  u = (w // UNIT_BYTES) ^ unitSwizzle(group)
  return plane * planeBytes + group * GROUP_BYTES + (u * GROUP_ROWS + rr) * UNIT_BYTES + w % UNIT_BYTES


def lrAddressGroups(numKSteps: int, planeBytes: int, waveSize: int = 64,
                    maxImmediate: int = 65535):
  """Group the (K step, b64) reads of one tile by lane-uniform address offset.

  Immediates stay within maxImmediate, which leaves room for the tile offset
  the read adds on top.  Returns (reps, readMap): reps[i] is the (k, c) whose
  per-lane address register i holds, and readMap[(k, c)] = (i, immediate).
  """
  reps: List[Tuple[int, int]] = []
  vecs: List[List[int]] = []
  readMap: Dict[Tuple[int, int], Tuple[int, int]] = {}
  for k in range(numKSteps):
    for c in range(OPERAND_READS):
      vec = [laneAddress(k, c, l, planeBytes) for l in range(waveSize)]
      for i, rep in enumerate(vecs):
        diffs = {a - b for a, b in zip(vec, rep)}
        if len(diffs) == 1 and 0 <= min(diffs) <= maxImmediate:
          readMap[(k, c)] = (i, diffs.pop())
          break
      else:
        readMap[(k, c)] = (len(reps), 0)
        reps.append((k, c))
        vecs.append(vec)
  return reps, readMap
