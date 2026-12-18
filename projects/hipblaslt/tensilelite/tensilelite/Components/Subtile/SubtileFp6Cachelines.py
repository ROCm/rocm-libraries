# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDS cacheline images for a canonical (K-contiguous) fp6 operand (see SubtileFp6Pipeline).

Image p holds cacheline p, bytes [128p, 128p + 128), of every row's DepthU;
K step k reads bytes [96k, 96k + 96), from image 3k/4 or straddling into the
next.

Within an image, each 8-row group is 1 KB filled by one 64-lane load, a row's
cacheline at 128 B per row so the load's lanes run along cachelines.  Row r of an
MFMA tile stores its 16 B unit u at slot u ^ (r / 2), which puts the 16 rows
of an MFMA read on distinct banks.

An MFMA lane l reads row r = l % 16 and K group q = l / 16 of a K step, 24 B
as three b64.  Its address is not linear in (r, q, k), so it lives in a
per-lane register, one per (K step, b64) read.
"""

from typing import Tuple

from ...Common.Utilities import SWIZZLE_BLOCK_ROWS, SWIZZLE_FP6_BLOCK_BYTES

CACHELINE_BYTES = 128
UNIT_BYTES = 16
GROUP_ROWS = 8
KSTEP_BYTES = SWIZZLE_FP6_BLOCK_BYTES // SWIZZLE_BLOCK_ROWS
# An MFMA lane's operand of a K step: 32 fp6 elements.
LANE_BYTES = 24
READ_BYTES = 8
OPERAND_READS = LANE_BYTES // READ_BYTES


def cachelineKRange(line: int) -> Tuple[int, int]:
  """K steps [start, end) that read cacheline `line`."""
  first = line * CACHELINE_BYTES // KSTEP_BYTES
  last = (line * CACHELINE_BYTES + CACHELINE_BYTES - 1) // KSTEP_BYTES
  return first, last + 1


def laneAddress(k: int, c: int, lane: int, imageBytes: int) -> int:
  """LDS byte (from the first image's start) of lane `lane`'s b64 read c of K step k."""
  r, q = lane % SWIZZLE_BLOCK_ROWS, lane // SWIZZLE_BLOCK_ROWS
  o = KSTEP_BYTES * k + LANE_BYTES * q + READ_BYTES * c
  line, w = o // CACHELINE_BYTES, o % CACHELINE_BYTES
  u = (w // UNIT_BYTES) ^ (r >> 1)
  return line * imageBytes + r * CACHELINE_BYTES + u * UNIT_BYTES + w % UNIT_BYTES
