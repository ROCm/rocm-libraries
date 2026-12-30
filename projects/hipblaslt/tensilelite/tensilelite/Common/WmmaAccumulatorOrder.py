# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Targets whose WMMAs are emitted so that consecutive WMMAs write different accumulators."""

from typing import Sequence


def wmmaAccumulatorOrderApplies(isa: Sequence[int]) -> bool:
  """True if consecutive WMMAs are kept on different accumulators for this ISA.

  Applies to ISA 12.5.0, the ISA of gfx1250 and gfx1250-strict. Other targets with
  the same WMMA instructions, such as gfx1251 (12.5.1), keep their emission order.
  """
  return tuple(isa) == (12, 5, 0)
