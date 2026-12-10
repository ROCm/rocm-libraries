# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Reduction atom (AICK-3607, F8): `RowReduce`, a max or a sum over one axis of the accumulators.

The accumulators of a wave hold a matrix in the `AccLayout` of the MMA atom. A row reduction keeps one
axis (`keep`) and reduces the other. It has two parts:

1. **In-lane fold.** The lane folds its own registers, in the order the caller gives them.
2. **Cross-lane stages.** The lanes that hold the same kept coordinate exchange values. One stage is one
   `warp_shuffle_xor` plus one combine. The atom derives the XOR masks from the layout.

| Layout           | `keep` | Stages              | Use                                  |
|------------------|--------|---------------------|--------------------------------------|
| 32 x 32 (S^T)    | `col`  | xor 32              | attention row max and row sum        |
| 16 x 16          | `row`  | xor 1, 2, 4, 8      | the 16-lane butterfly of other kernels |

The fold order is not a tuning knob: a float sum depends on the order. Pass the order of the kernel you
compare with.

`WaveAll` (F11) is the wave-wide vote: true when the predicate holds on every lane of the wave. It uses one
ballot (`wave_all`), no lane exchange.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Sequence, Tuple

from .epilogue import AccLayout

__all__ = ["RowReduce", "WaveAll"]

_COMBINES = ("max", "sum")
_KEEPS = ("row", "col")


@dataclass(frozen=True)
class RowReduce:
    """`combine` (`"max"` or `"sum"`) over the axis that `keep` does not name.

    **acc** is the accumulator layout. It must have an encoding (`AccLayout.for_atom`).
    **keep** is `"col"` (one result per column) or `"row"`.
    """

    acc: AccLayout
    combine: str
    keep: str = "col"

    def __post_init__(self) -> None:
        if self.combine not in _COMBINES:
            raise ValueError(
                f"combine must be one of {_COMBINES}, got {self.combine!r}"
            )
        if self.keep not in _KEEPS:
            raise ValueError(f"keep must be one of {_KEEPS}, got {self.keep!r}")
        self.stages  # noqa: B018 -- derive once to refuse a layout without a closed lane group

    # -- host side --------------------------------------------------------------------------------
    def _kept(self, lane: int) -> frozenset:
        axis = 1 if self.keep == "col" else 0
        return frozenset(
            self.acc.coords_int(lane, r)[axis] for r in range(self.acc.regs)
        )

    @cached_property
    def stages(self) -> Tuple[int, ...]:
        """The XOR masks of the cross-lane stages, low bit first."""
        kept = [self._kept(lane) for lane in range(64)]
        masks = tuple(
            1 << bit
            for bit in range(6)
            if all(kept[lane ^ (1 << bit)] == kept[lane] for lane in range(64))
        )
        for lane in range(64):
            same = sum(1 for other in range(64) if kept[other] == kept[lane])
            if same != 1 << len(masks):
                raise ValueError(
                    f"RowReduce: {same} lanes hold the {self.keep}s of lane {lane}, but the XOR "
                    f"masks {masks} reach {1 << len(masks)}"
                )
        return masks

    # -- IR side ----------------------------------------------------------------------------------
    def fold(self, b: Any, x: Any, v: Any) -> Any:
        """One in-lane step: `max(x, v)` or `x + v`."""
        return b.fmax(x, v) if self.combine == "max" else b.fadd(x, v)

    def across(self, b: Any, x: Any) -> Any:
        """The cross-lane stages on the folded value `x`."""
        for mask in self.stages:
            x = self.fold(b, x, b.warp_shuffle_xor(x, mask))
        return x

    def __call__(self, b: Any, values: Sequence[Any], init: Any) -> Any:
        """Fold `values` (in this order) into `init`, then run the cross-lane stages. `init` is an IR
        value or a float.

        All `values` must hold the same kept coordinate in each lane. In the 32 x 32 layout with
        `keep="col"` every register of the lane does. In the 16 x 16 layout with `keep="row"` a lane
        holds 4 rows: pass one register per atom, not the 4 registers of one atom."""
        x = b.const_f32(init) if isinstance(init, (int, float)) else init
        for v in values:
            x = self.fold(b, x, v)
        return self.across(b, x)


@dataclass(frozen=True)
class WaveAll:
    """Wave-wide vote: an `i1` that is true when `pred` is true on every lane of the wave."""

    def __call__(self, b: Any, pred: Any) -> Any:
        flag = b.select(pred, b.const_i32(1), b.const_i32(0))
        return b.cmp_ne(b.wave_all(flag), b.const_i32(0))
