# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`TilePipeline` (A6): the one atom that places operations (AICK-3607, WP5).

A GEMM loop body is a reference stream of MFMA calls with groups of other operations placed between
them: global loads, LDS writes, LDS reads. Where a group goes decides whether the memory operations
hide behind the MFMAs. LLVM moves `ds_write` and VMEM operations unless a fence surrounds them, so the
pipeline puts a fence before and after each placed group.

This module covers one loop form: the single-buffered K slab of the gfx942 K64 kernel (`SlabPipeline`).

    top      : issue the global loads of slab s+1
    phase A  : MFMA of K halves 0 .. n-2       | read K halves 1 .. n-1 of slab s (and the loads)
    barrier 1: every wave finished reading slab s
    phase B1 : MFMA of the last K half, part 1  | write slab s+1 to LDS
    barrier 2: slab s+1 is in LDS
    phase B2 : MFMA of the last K half, rest    | read K half 0 of slab s+1

Two tiers (plan section A6):

- **Author tier.** `SlabPipeline()` uses `Placement()`, the defaults. The kernel names the groups and
  sets no position.
- **Tuning tier.** A `Placement` with other values, taken from a tuning table. `ld_span`, `dsw_at` and
  `split` are the only knobs. A kernel file holds no placement literal.

A group is a list of thunks (functions without arguments that emit one operation), in issue order.
The kernel builds the thunks and the pipeline decides when each runs. The pipeline never builds IR
itself except fences and barriers, which go through `rocke.tiling.sync`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

from .sync import barrier as sync_barrier
from .sync import fence as sync_fence

__all__ = ["Placement", "SlabPipeline", "spread_slots"]

Thunk = Callable[[], None]


@dataclass(frozen=True)
class Placement:
    """The tuning knobs of `SlabPipeline`. The defaults are the author tier.

    **ld_span** is the part of phase A over which the next slab's global loads spread. 0 issues them
    all at the top of the loop body.
    **dsw_at** is the MFMA index in phase B1 where the LDS writes start.
    **split** is the number of MFMAs of the last K half that belong to phase B1. 0 means 5/8 of them.
    **fence** puts a scheduling fence around each placed group.
    """

    ld_span: float = 0.0
    dsw_at: int = 2
    split: int = 0
    fence: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.ld_span <= 1.0:
            raise ValueError(f"ld_span must be in [0, 1], got {self.ld_span}")
        if self.dsw_at < 0 or self.split < 0:
            raise ValueError("dsw_at and split must be >= 0")


def spread_slots(
    n_ops: int, n_items: int, first: int, last: int
) -> Dict[int, List[int]]:
    """Slots for `n_items` groups over a stream of `n_ops` operations: item `j` runs after operation
    `min(first + j * step, n_ops - 1)`, with `step = max(1, (last - first) // n_items)`.
    """
    slots: Dict[int, List[int]] = {}
    if n_items:
        step = max(1, (last - first) // n_items)
        for j in range(n_items):
            slots.setdefault(min(first + j * step, n_ops - 1), []).append(j)
    return slots


class SlabPipeline:
    """Place the groups of one trip of the single-buffered K-slab loop."""

    def __init__(self, b: Any, placement: Placement | None = None):
        self.b = b
        self.placement = placement or Placement()

    # -- primitives -------------------------------------------------------------------------------
    def fence(self) -> None:
        if self.placement.fence:
            sync_fence(self.b)

    def barrier(self) -> None:
        """A workgroup barrier with a fence on each side (barrier 1 and 2 of the loop)."""
        self.fence()
        sync_barrier(self.b)
        self.fence()

    def _run(self, mfmas: Sequence[Thunk], slots: Dict[int, List[Thunk]]) -> None:
        for n, mfma in enumerate(mfmas):
            mfma()
            for group in slots.get(n, []):
                self.fence()
                group()
                self.fence()

    # -- the phases -------------------------------------------------------------------------------
    def split_loads(self, loads: Sequence[Thunk], phases: int) -> List[List[Thunk]]:
        """Cut the global loads over the `phases` streams of phase A (the first stream gets the most)."""
        if not loads:
            return [[] for _ in range(phases)]
        per = -(-len(loads) // phases)
        return [list(loads[h * per : (h + 1) * per]) for h in range(phases)]

    def phase_a(
        self, mfmas: Sequence[Thunk], loads: Sequence[Thunk], reads: Sequence[Thunk]
    ) -> None:
        """One stream of phase A. `loads` are spread over the first `ld_span` of the stream, the
        `reads` of the next K half after them."""
        slots: Dict[int, List[Thunk]] = {}
        span = 0
        if loads:
            span = max(len(loads), int(len(mfmas) * self.placement.ld_span))
            step = max(1, span // len(loads))
            for j, t in enumerate(loads):
                slots.setdefault(min(j * step, len(mfmas) - 1), []).append(t)
        first = span // 2 + 1 if loads else 1
        rstep = max(1, (len(mfmas) - 8 - first + 1) // max(1, len(reads)))
        for j, t in enumerate(reads):
            slots.setdefault(min(first + j * rstep, len(mfmas) - 1), []).append(t)
        self._run(mfmas, slots)

    def phase_b1(self, mfmas: Sequence[Thunk], writes: Sequence[Thunk]) -> List[Thunk]:
        """The first part of the last K half, with the LDS writes. Returns the MFMAs left for phase B2."""
        split_at = self.placement.split or (len(mfmas) * 5 // 8)
        part = list(mfmas[:split_at])
        first, last = self.placement.dsw_at, max(
            self.placement.dsw_at + 1, split_at * 3 // 4
        )
        slots = {
            n: [writes[j] for j in js]
            for n, js in spread_slots(len(part), len(writes), first, last).items()
        }
        if part:
            self._run(part, slots)
        else:
            for w in writes:
                w()
        return list(mfmas[split_at:])

    def phase_b2(self, mfmas: Sequence[Thunk], reads: Sequence[Thunk]) -> None:
        """The rest of the last K half, with the reads of K half 0 of the next slab."""
        slots = {
            n: [reads[j] for j in js]
            for n, js in spread_slots(
                len(mfmas), len(reads), 0, max(1, len(mfmas) - 4)
            ).items()
        }
        if mfmas:
            self._run(mfmas, slots)
        else:
            for r in reads:
                r()
