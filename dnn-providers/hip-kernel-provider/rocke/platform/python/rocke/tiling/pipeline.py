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


# -- the LDS-DMA ring -----------------------------------------------------------------------------
@dataclass(frozen=True)
class RingPlacement:
    """Tuning knobs of `RingPipeline`. The defaults are the author tier.

    **dma_pos**: where a trip issues the next slab's DMA ops. `pre`: before the MFMAs; `mix`: between
    them, spread over the first `dma_spread` of the stream; `post`: after the last MFMA.
    """

    dma_pos: str = "pre"
    dma_spread: float = 0.0

    def __post_init__(self) -> None:
        if self.dma_pos not in ("pre", "mix", "post"):
            raise ValueError(f"dma_pos must be pre, mix or post, got {self.dma_pos!r}")
        if not 0.0 <= self.dma_spread <= 1.0:
            raise ValueError(f"dma_spread must be in [0, 1], got {self.dma_spread}")


class RingPipeline:
    """A ring of `stages` LDS slots filled by asynchronous loads (LDS-DMA).

    One trip: wait for the oldest slab, barrier, issue the slab `stages - 1` ahead into the slot that
    just became free, run the MFMAs of the current slot. The waits come from a `SyncLedger`, which
    also checks that the trip is a steady state. The prologue always issues `stages - 1` slabs; slabs
    past the end of K repeat the last slab (no trip reads them).

    **ops_per_slab** is the number of DMA operations one issuing wave puts in flight per slab.
    **role_test** emits the IR bool `wave < dma_waves` when only some waves issue DMA, else `None`.

    Order of one trip in the kernel: `begin_trip`, build the DMA thunks, `place_dma` (a `pre`
    placement issues them here, before the LDS reads), the LDS reads, `run_trip`.
    """

    def __init__(
        self,
        b: Any,
        target: Any,
        stages: int,
        ops_per_slab: int,
        placement: RingPlacement | None = None,
        role_test: Callable[[], Any] | None = None,
    ):
        from .sync import Counter, SyncLedger

        if stages < 2:
            raise ValueError(f"a ring needs at least 2 stages, got {stages}")
        self.b, self.stages, self.ops_per_slab = b, stages, ops_per_slab
        self.placement = placement or RingPlacement()
        self.role_test = role_test  # emits a fresh `wave < dma_waves` compare per use
        self.ledger = SyncLedger(target)
        self._vm = Counter.VM
        self._loop = None

    # -- role -------------------------------------------------------------------------------------
    def _issue(self, thunks: Sequence[Thunk]) -> None:
        if self.role_test is None:
            for t in thunks:
                t()
            return
        with self.b.scf_if(self.role_test()):
            for t in thunks:
                t()

    # -- prologue, trip, drain --------------------------------------------------------------------
    def prologue(self, slab_ops: Callable[[int], Sequence[Thunk]]) -> None:
        """Issue slabs 0 .. stages-2. `slab_ops(slot)` returns the DMA thunks of slab `slot`."""
        for slot in range(self.stages - 1):
            self._issue(slab_ops(slot))
            self.ledger.issue(self._vm, self.ops_per_slab, ring="slab")
        self._loop = self.ledger.loop()
        self._loop.__enter__()

    def begin_trip(self, kiv: Any, step: Any):
        """Emit the slot of this trip, the derived wait and the barrier. Returns `(cur, next_slot)`."""
        b = self.b
        stages_c = b.const_i32(self.stages)
        ki = b.div(kiv, step)
        cur = b.mod(ki, stages_c)
        self.ledger.wait(b, self.ledger.oldest("slab"))
        self.ledger.barrier(b)
        nxt = b.mod(b.add(ki, b.const_i32(self.stages - 1)), stages_c)
        return cur, nxt

    def next_k(self, kiv: Any, step: int, last_k: Any) -> Any:
        """K offset of the slab `stages - 1` ahead, clamped to the last slab."""
        b = self.b
        return b.smin(b.add(kiv, b.const_i32((self.stages - 1) * step)), last_k)

    def place_dma(self, dma: Sequence[Thunk]) -> List[Thunk]:
        """Record this trip's slab in the ledger. A `pre` placement issues the thunks now; the
        other placements return them for `run_trip`."""
        self.ledger.issue(self._vm, self.ops_per_slab, ring="slab")
        if self.placement.dma_pos == "pre":
            self._issue(dma)
            return []
        return list(dma)

    def run_trip(
        self,
        dma: Sequence[Thunk],
        mfma_stream: Callable[[List[Any]], List[Thunk]],
        accs: List[Any],
    ) -> List[Any]:
        """Run the MFMA stream with the DMA thunks that `place_dma` returned. `mfma_stream(acc_list)`
        returns thunks that update `acc_list` in place. Returns the accumulators after the trip.
        """
        b = self.b
        pos = self.placement.dma_pos
        if not dma:
            for m in mfma_stream(accs):
                m()
            return accs

        def with_dma(acc_list):
            mfmas = mfma_stream(acc_list)
            if pos == "post":
                for m in mfmas:
                    m()
                for t in dma:
                    t()
                return
            pending = list(dma)
            per = (
                max(
                    1,
                    int(len(mfmas) * (self.placement.dma_spread or 1.0))
                    // len(pending),
                )
                if pending
                else 0
            )
            for n, m in enumerate(mfmas, start=1):
                m()
                if pending and n % per == 0:
                    pending.pop(0)()
            for t in pending:
                t()

        if self.role_test is None:
            with_dma(accs)
            return accs
        branch = b.scf_if_else(self.role_test(), result_types=[v.type for v in accs])
        with branch as (then_ctx, else_ctx):
            with then_ctx:
                acc_d = list(accs)
                with_dma(acc_d)
                b.scf_yield(*acc_d)
            with else_ctx:
                acc_c = list(accs)
                for m in mfma_stream(acc_c):
                    m()
                b.scf_yield(*acc_c)
        return list(branch.results)

    def drain(self) -> None:
        """Close the loop (steady-state check) and wait for every slab in flight."""
        if self._loop is not None:
            self._loop.__exit__(None, None, None)
            self._loop = None
        self.ledger.drain(self.b, self._vm)


__all__ += ["RingPlacement", "RingPipeline"]
