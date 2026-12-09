# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`TilePipeline` (A6): the one atom that places operations (AICK-3607, WP5).

A GEMM loop body is a reference stream of MFMA calls with groups of other operations placed between
them: global loads, LDS writes, LDS reads. Where a group goes decides whether the memory operations
hide behind the MFMAs. LLVM moves `ds_write` and VMEM operations unless a fence surrounds them, so the
pipeline puts a fence before and after each placed group.

This module covers three loop forms. They share the atoms (copy, reader, `MmaAtom`, `SyncLedger`):

- `SlabPipeline`: the single-buffered K slab of the gfx942 K64 kernel. One trip:
- `RingPipeline`: a ring of `stages` LDS-DMA slots, barrier at the top of the trip (gfx950).
- `MidBarrierRing`: two LDS-DMA slots, barrier inside the trip, K group 0 carried in registers (gfx950).
- `PingPongRing`: a ring of LDS-DMA slots shared by two wave groups half a trip apart (gfx950).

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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .sync import barrier as sync_barrier
from .sync import fence as sync_fence
from .sync import priority as sync_priority

__all__ = ["KLoop", "Placement", "SlabPipeline", "spread_slots"]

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


class KLoop:
    """The K loop of a GEMM: slabs of `step` elements over `k_len` elements.

    It owns the loop bounds and the K offsets that the pipelines and movers take: the offset of a
    slab (`k`), of the last slab (`last`), and of the slab `n` trips ahead, clamped (`ahead`).
    `run` emits the loop; `carry` ends a trip with the values the next trip receives.
    """

    def __init__(self, b: Any, k_len: int, step: int):
        if step < 1 or k_len % step:
            raise ValueError(f"K={k_len} is not a multiple of the slab {step}")
        self.b, self.k_len, self.step = b, k_len, step

    @property
    def slabs(self) -> int:
        return self.k_len // self.step

    def k(self, slab: int) -> Any:
        """K offset of slab `slab`, clamped to the last slab (a prologue past the end of K repeats
        the last slab)."""
        return self.b.const_i32(min(slab, self.slabs - 1) * self.step)

    def step_value(self) -> Any:
        return self.b.const_i32(self.step)

    def last(self) -> Any:
        return self.b.const_i32(self.k_len - self.step)

    def ahead(self, kiv: Any, n: int) -> Any:
        """K offset of the slab `n` trips after the trip at `kiv`, clamped to the last slab."""
        b = self.b
        return b.smin(b.add(kiv, b.const_i32(n * self.step)), self.last())

    def run(
        self,
        init: Sequence[Tuple[str, Any]],
        first: int = 0,
        trips: int | None = None,
        iv_name: str = "k",
    ):
        """Emit the loop over slabs `first .. first + trips` (default: to the end) with carried
        values `init` (`(name, value)` pairs). Use as `with loop.run(init) as (kiv, state)`; the
        object has `.results` after the block."""
        c = self.b.const_i32
        end = self.slabs if trips is None else first + trips
        if not 0 <= first <= end <= self.slabs:
            raise ValueError(f"slabs {first} .. {end} outside 0 .. {self.slabs}")
        return self.b.scf_for_iter(
            c(first * self.step),
            c(end * self.step),
            c(self.step),
            list(init),
            iv_name=iv_name,
        )

    def carry(self, *values: Any) -> None:
        """End the trip: the values the next trip receives (the accumulators first)."""
        self.b.scf_yield(*values)

    @staticmethod
    def count(b: Any, extent: Any, tile: int) -> Any:
        """The number of tiles of `tile` elements in `extent` (an IR value): `extent / tile`."""
        return b.div(extent, b.const_i32(tile))

    @staticmethod
    def first(b: Any, tile_index: Any, tile: int) -> Any:
        """The first element of tile `tile_index`: `tile_index * tile`."""
        return b.mul(tile_index, b.const_i32(tile))

    @staticmethod
    def next_trip(b: Any, *values: Any) -> None:
        """End the trip of a loop made by `tiles`: the values the next trip receives."""
        b.scf_yield(*values)

    @staticmethod
    def tiles(
        b: Any,
        first: Any,
        end: Any,
        init: Sequence[Tuple[str, Any]],
        iv_name: str = "kt",
        keep_last_barrier: bool = True,
    ):
        """A loop over tile indices `first .. end` (step 1; ints or IR values, so runtime bounds
        work). The attention KV loop. **keep_last_barrier** keeps a barrier at the end of the body:
        it is the WAR guard of a single LDS buffer, not a rendezvous the lowering may remove.
        """
        c = b.const_i32
        lo = c(first) if isinstance(first, int) else first
        hi = c(end) if isinstance(end, int) else end
        return b.scf_for_iter(
            lo,
            hi,
            c(1),
            list(init),
            iv_name=iv_name,
            elide_trailing_barrier=not keep_last_barrier,
        )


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
    **guard** applies when only some waves issue DMA. `stream`: the DMA waves and the other waves
    take two branches, each with the whole MFMA stream (the f8 control, `plr2`). `op`: one MFMA
    stream, each DMA op in its own branch (the f16 control's ring). Same result, other code.
    """

    dma_pos: str = "pre"
    dma_spread: float = 0.0
    guard: str = "stream"

    def __post_init__(self) -> None:
        if self.dma_pos not in ("pre", "mix", "post"):
            raise ValueError(f"dma_pos must be pre, mix or post, got {self.dma_pos!r}")
        if self.guard not in ("stream", "op"):
            raise ValueError(f"guard must be stream or op, got {self.guard!r}")
        if not 0.0 <= self.dma_spread <= 1.0:
            raise ValueError(f"dma_spread must be in [0, 1], got {self.dma_spread}")


def _run_with_dma(
    b: Any,
    placement: "RingPlacement",
    role_test: Callable[[], Any] | None,
    dma: Sequence[Thunk],
    mfma_stream: Callable[[List[Any]], List[Thunk]],
    accs: List[Any],
) -> List[Any]:
    """Run an MFMA stream with DMA thunks placed by `placement` (`mix`: one thunk after each slice
    of the first `dma_spread` of the stream; `post`: after the last MFMA; `pre` thunks were issued
    before). With `role_test`, the DMA waves and the other waves take two branches that return the
    accumulators. Returns the accumulators after the stream.
    """
    pos = placement.dma_pos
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
        per = max(1, int(len(mfmas) * (placement.dma_spread or 1.0)) // len(pending))
        for n, m in enumerate(mfmas, start=1):
            m()
            if pending and n % per == 0:
                pending.pop(0)()
        for t in pending:
            t()

    if role_test is None:
        with_dma(accs)
        return accs
    if placement.guard == "op":

        def guarded(t):
            def run():
                with b.scf_if(role_test()):
                    t()

            return run

        dma = [guarded(t) for t in dma]
        with_dma(accs)
        return accs
    branch = b.scf_if_else(role_test(), result_types=[v.type for v in accs])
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

    def issue(self, thunks: Sequence[Thunk]) -> None:
        """Issue DMA thunks that `place_dma` returned outside `run_trip` (for example after the
        priority drops), guarded by the wave role."""
        self._issue(thunks)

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
        return _run_with_dma(
            self.b, self.placement, self.role_test, dma, mfma_stream, accs
        )

    def drain(self) -> None:
        """Close the loop (steady-state check) and wait for every slab in flight."""
        if self._loop is not None:
            self._loop.__exit__(None, None, None)
            self._loop = None
        self.ledger.drain(self.b, self._vm)


__all__ += ["RingPlacement", "RingPipeline"]


# -- the two-slot ring with the barrier inside the trip -------------------------------------------
class MidBarrierRing:
    """Two LDS slots. The barrier sits inside the trip, and K group 0 of the next slab is carried
    in registers (the rocBLAS `PLR=1` shape).

    Trip `t`, with K group 0 of slab `t` already in registers:

        read K group 1 of slab t | MFMA group 0 | wait for slab t+1 | barrier
        read K group 0 of slab t+1 | MFMA group 1, with the DMA of slab t+2 into the slot of slab t

    Both sides of the barrier have MFMA work. After the barrier every wave has read all of slab `t`,
    so its slot is free: the DMA runs two slabs ahead with only two slots, and each slab has one trip
    to land. The waits come from a `SyncLedger`.

    **ops_per_slab** is the number of DMA operations one issuing wave puts in flight per slab.
    **placement** places the DMA thunks in the MFMA stream of group 1. The author tier is
    `RingPlacement("mix")`: one thunk after each slice of the whole stream.
    **role_test** emits the IR bool `wave < dma_waves` when only some waves issue DMA, else `None`.
    **prio** is the wave priority around the MFMA streams (0: no `s_setprio`).
    """

    stages = 2
    k_groups = 2

    def __init__(
        self,
        b: Any,
        target: Any,
        ops_per_slab: int,
        placement: RingPlacement | None = None,
        role_test: Callable[[], Any] | None = None,
        prio: int = 0,
    ):
        from .sync import Counter, SyncLedger

        self.b, self.ops_per_slab = b, ops_per_slab
        self.placement = placement or RingPlacement("mix")
        self.role_test = role_test
        self.prio = prio
        self.ledger = SyncLedger(target)
        self._vm = Counter.VM

    def _issue(self, thunks: Sequence[Thunk]) -> None:
        self.ledger.issue(self._vm, self.ops_per_slab, ring="slab")
        if self.role_test is None:
            for t in thunks:
                t()
            return
        with self.b.scf_if(self.role_test()):
            for t in thunks:
                t()

    def _priority(self, level: int) -> None:
        if self.prio:
            from .sync import priority

            priority(self.b, level)

    def prologue(
        self,
        slab_ops: Callable[[int], Sequence[Thunk]],
        read_group: Callable[[Any, int], List[Any]],
    ) -> List[Any]:
        """Issue slab 0, wait for it, barrier, issue slab 1. Returns K group 0 of slab 0 (registers).
        `slab_ops(slab)` returns the DMA thunks of slab `slab` into slot `slab`."""
        b = self.b
        self._issue(slab_ops(0))
        self.ledger.wait(b, self.ledger.oldest("slab"))
        self.ledger.barrier(b)
        self._issue(slab_ops(1))
        return read_group(b.const_i32(0), 0)

    def steady(self):
        """Context of the loop body: checks that a trip leaves the ring as it found it."""
        return self.ledger.loop()

    def next_k(self, kiv: Any, step: int, last_k: Any) -> Any:
        """K offset of the slab two trips ahead, clamped to the last slab."""
        b = self.b
        return b.smin(b.add(kiv, b.const_i32(2 * step)), last_k)

    def trip(
        self,
        kiv: Any,
        step: Any,
        accs: List[Any],
        first: List[Any],
        read_group: Callable[[Any, int], List[Any]],
        mfma_stream: Callable[[List[Any]], Callable[[List[Any]], List[Thunk]]],
        dma: Callable[[Any], Sequence[Thunk]] | None,
        read_next: bool = True,
    ) -> Tuple[List[Any], List[Any] | None]:
        """One trip. `first` is K group 0 of this slab. `read_group(slot, kk)` reads a K group,
        `mfma_stream(values)(acc_list)` returns MFMA thunks, `dma(slot)` returns the DMA thunks of the
        slab two ahead (`None`: no DMA). Returns `(accs, K group 0 of the next slab or None)`.
        """
        b = self.b
        cur = b.mod(b.div(kiv, step), b.const_i32(self.stages))
        nxt = b.sub(b.const_i32(1), cur)
        second = read_group(cur, 1)
        self._priority(self.prio)
        for m in mfma_stream(first)(accs):
            m()
        self._priority(0)
        first_next = None
        if read_next:
            self.ledger.wait(b, self.ledger.oldest("slab"))
            self.ledger.barrier(b)
            first_next = read_group(nxt, 0)
        thunks: List[Thunk] = []
        if dma is not None:
            thunks = list(dma(cur))
            self.ledger.issue(self._vm, self.ops_per_slab, ring="slab")
        self._priority(self.prio)
        if thunks and self.placement.dma_pos == "pre":
            if self.role_test is None:
                for t in thunks:
                    t()
            else:
                with b.scf_if(self.role_test()):
                    for t in thunks:
                        t()
            thunks = []
        accs = _run_with_dma(
            b, self.placement, self.role_test, thunks, mfma_stream(second), list(accs)
        )
        self._priority(0)
        return accs, first_next

    def drain(self) -> None:
        """Wait for every slab in flight (emits nothing when none is)."""
        self.ledger.drain(self.b, self._vm)


__all__ += ["MidBarrierRing"]


# -- two wave groups, half a trip apart -----------------------------------------------------------
@dataclass(frozen=True)
class PingPongPlacement:
    """Tuning knob of `PingPongRing`. The default is the author tier.

    **dma_first**: the lead group issues the DMA of the slab ahead before its LDS reads (else after).
    """

    dma_first: bool = True


class PingPongRing:
    """A ring of `stages` LDS-DMA slots shared by two wave groups that run half a trip apart.

    The lead group reads slab `t` while the lag group runs the MFMAs of slab `t - 1`, then they swap.
    Every SIMD then always has one wave with MFMA work. Both groups pass two barriers per slab:

        lead, trip t: DMA of slab t + stages - 1 | read slab t | barrier | MFMA slab t
                      | wait for slab t + 1 | barrier
        lag, head   : DMA of slab stages - 1 | barrier | read slab 0 | wait for slab 1 | barrier
        lag, trip t : DMA of slab t + stages - 1 | MFMA slab t - 1 | barrier | read slab t
                      | wait for slab t + 1 | barrier
        lag, tail   : MFMA of the last slab

    Each group is its own wave program, so each has its own `SyncLedger` (forked after the prologue).

    **ops_per_slab** is the number of DMA operations one issuing wave puts in flight per slab.
    **lag_issues**: the lag waves issue DMA too (else only the lead waves do).
    **role_test** emits the IR bool `wave < dma_waves` when only some waves issue DMA, else `None`.
    **prio** is the wave priority around the MFMAs (0: no `s_setprio`).
    """

    def __init__(
        self,
        b: Any,
        target: Any,
        stages: int,
        ops_per_slab: int,
        lag_issues: bool = True,
        placement: PingPongPlacement | None = None,
        role_test: Callable[[], Any] | None = None,
        prio: int = 0,
    ):
        from .sync import Counter, SyncLedger

        if stages < 2:
            raise ValueError(f"a ring needs at least 2 stages, got {stages}")
        if not lag_issues and role_test is None:
            # The lag ledger starts empty; without a guard the lag waves would issue DMA and then
            # read it with no wait.
            raise ValueError(
                "lag_issues=False needs a role_test that excludes the lag waves"
            )
        self.b, self.stages, self.ops_per_slab = b, stages, ops_per_slab
        self.ahead = stages - 1
        self.lag_issues = lag_issues
        self.placement = placement or PingPongPlacement()
        self.role_test = role_test
        self.prio = prio
        self._vm = Counter.VM
        self.ledger = SyncLedger(target)  # the shared prologue
        self.lead = self.lag = None

    # -- helpers ----------------------------------------------------------------------------------
    def _issue(self, ledger: Any, thunks: Sequence[Thunk]) -> None:
        ledger.issue(self._vm, self.ops_per_slab, ring="slab")
        if self.role_test is None:
            for t in thunks:
                t()
            return
        with self.b.scf_if(self.role_test()):
            for t in thunks:
                t()

    def _wait_barrier(self, ledger: Any) -> None:
        if ledger.pending(self._vm, "slab"):
            ledger.wait(self.b, ledger.oldest("slab"))
        ledger.barrier(self.b)

    def _mfma(self, thunks: Sequence[Thunk]) -> None:
        from .sync import priority

        if self.prio:
            priority(self.b, self.prio)
        for m in thunks:
            m()
        if self.prio:
            priority(self.b, 0)

    def groups(self, lead_test: Callable[[], Any]):
        """The two wave programs: `with ring.groups(test) as (lead, lag)`, then `with lead:` and
        `with lag:`. `lead_test` emits the IR bool of the lead waves (`WaveGrid.role_test`).
        """
        return self.b.scf_if_else(lead_test())

    def slot(self, kiv: Any, step: Any) -> Any:
        """Ring slot of the slab at K offset `kiv`."""
        b = self.b
        return b.mod(b.div(kiv, step), b.const_i32(self.stages))

    def ahead_slab(self, kiv: Any, step: int, last_k: Any) -> Tuple[Any, Any]:
        """`(slot, K offset)` of slab `t + stages - 1` (K clamped to the last slab). It goes into the
        slot of slab `t - 1`."""
        b = self.b
        ki = b.div(kiv, b.const_i32(step))
        slot = b.mod(b.add(ki, b.const_i32(self.ahead)), b.const_i32(self.stages))
        return slot, b.smin(b.add(kiv, b.const_i32(self.ahead * step)), last_k)

    # -- prologue ---------------------------------------------------------------------------------
    def prologue(self, slab_ops: Callable[[int], Sequence[Thunk]]) -> None:
        """Issue slabs 0 .. stages-2 (every DMA wave), wait for slab 0, barrier. Then fork one
        ledger per group."""
        for slab in range(self.ahead):
            self._issue(self.ledger, slab_ops(slab))
        self._wait_barrier(self.ledger)
        self.lead = self.ledger.fork()
        self.lag = self.ledger.fork(inherit=self.lag_issues)

    def steady(self, group: str):
        """Context of a group's loop body: checks that a trip leaves that group's ring as it found it."""
        return (self.lead if group == "lead" else self.lag).loop()

    # -- lead group -------------------------------------------------------------------------------
    def lead_trip(
        self,
        accs: List[Any],
        read: Callable[[], Any],
        mfma_stream: Callable[[Any], Callable[[List[Any]], List[Thunk]]],
        dma: Callable[[], Sequence[Thunk]],
    ) -> List[Any]:
        """One lead trip. `read()` reads this trip's slab and returns the operands;
        `mfma_stream(operands)(acc_list)` returns MFMA thunks; `dma()` builds the DMA thunks of the
        slab ahead, where they are issued (the IR order of the address math follows the control).
        """
        if self.placement.dma_first:
            self._issue(self.lead, dma())
            ops = read()
        else:
            ops = read()
            self._issue(self.lead, dma())
        self.lead.barrier(self.b)
        self._mfma(mfma_stream(ops)(accs))
        self._wait_barrier(self.lead)
        return accs

    # -- lag group --------------------------------------------------------------------------------
    def lag_head(
        self, read: Callable[[], Any], dma: Callable[[], Sequence[Thunk]]
    ) -> Any:
        """Before the lag loop: the DMA of slab `stages - 1`, barrier, read slab 0, wait, barrier."""
        if self.lag_issues:
            self._issue(self.lag, dma())
        self.lag.barrier(self.b)
        ops = read()
        self._wait_barrier(self.lag)
        return ops

    def lag_trip(
        self,
        accs: List[Any],
        carried: Any,
        read: Callable[[], Any],
        mfma_stream: Callable[[Any], Callable[[List[Any]], List[Thunk]]],
        dma: Callable[[], Sequence[Thunk]],
    ) -> Tuple[List[Any], Any]:
        """One lag trip: MFMA of the carried slab `t - 1`, then read slab `t`. Returns
        `(accs, operands of slab t)`."""
        if self.lag_issues:
            self._issue(self.lag, dma())
        self._mfma(mfma_stream(carried)(accs))
        self.lag.barrier(self.b)
        ops = read()
        self._wait_barrier(self.lag)
        return accs, ops

    def lag_tail(
        self,
        accs: List[Any],
        carried: Any,
        mfma_stream: Callable[[Any], Callable[[List[Any]], List[Thunk]]],
    ) -> List[Any]:
        """After the lag loop: the MFMAs of the last slab."""
        self._mfma(mfma_stream(carried)(accs))
        return accs

    def drain(self, group: str) -> None:
        """Wait for every slab the group has in flight (emits nothing when none is)."""
        ledger = self.lead if group == "lead" else self.lag
        ledger.drain(self.b, self._vm)


__all__ += ["PingPongPlacement", "PingPongRing"]


# -- the double-buffered register-staged slab (gfx942 K32) ----------------------------------------
@dataclass(frozen=True)
class TwoSlotPlacement:
    """Tuning knobs of `TwoSlotPipeline`. The defaults are the author tier.

    **schedule** selects the trip form. `simple`: read the whole slab, run its MFMAs, write the next
    slab, barrier. `pipe`: the fragments of the current slab come in registers from the trip before;
    the LDS writes of the next slab spread over the MFMAs of K half 0, the reads of the next slab's
    fragments over K half 1.
    **depth** is the number of slabs in flight in registers ahead of the LDS slab (`pipe` only).
    **prio** is the wave priority around the MFMAs (`simple` only; 0 emits no `s_setprio`).
    **fence** puts a fence around the read group and the write group (`simple` only). The `pipe` form
    always fences its placed groups: without the fences LLVM moves them.
    """

    schedule: str = "simple"
    depth: int = 1
    prio: int = 0
    fence: bool = True

    def __post_init__(self) -> None:
        if self.schedule not in ("simple", "pipe"):
            raise ValueError(f"schedule must be simple or pipe, got {self.schedule!r}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.depth > 1 and self.schedule != "pipe":
            raise ValueError("depth > 1 needs schedule='pipe'")
        if not 0 <= self.prio <= 3:
            raise ValueError(f"prio must be in [0, 3], got {self.prio}")


class TwoSlotPipeline:
    """Two LDS slots filled through registers. Slab `s` sits in slot `s % 2`.

    `simple` trip `s`:

        top    : issue the global loads of slab s+1 into registers | fence
        reads  : all fragments of slab s
        MFMAs  : the whole slab (optional priority)                 | fence
        writes : slab s+1 into slot (s+1) % 2 | barrier

    `pipe` trip `s`, with the fragments of slab `s` and `depth` slabs in registers:

        top      : issue the global loads of slab s+1+depth | fence
        half 0   : MFMAs of K half 0   | the writes of slab s+1 (the oldest register slab)
        barrier  : slab s+1 is in its slot
        half 1   : MFMAs of K half 1   | the reads of slab s+1's fragments

    The writes of `pipe` target the slot of slab `s-1`: every wave finished reading it at the
    barrier of trip `s-1`. The kernel builds the thunks; the pipeline decides when each runs.
    """

    stages = 2

    def __init__(self, b: Any, placement: TwoSlotPlacement | None = None):
        self.b = b
        self.placement = placement or TwoSlotPlacement()

    def _fence(self, always: bool = False) -> None:
        if always or self.placement.fence:
            sync_fence(self.b)

    def slots(self, kiv: Any, step: Any) -> Tuple[Any, Any]:
        """IR values `(current slot, other slot)` of the trip at K offset `kiv`."""
        b = self.b
        cur = b.mod(b.div(kiv, step), b.const_i32(2))
        return cur, b.sub(b.const_i32(1), cur)

    @property
    def lookahead(self) -> int:
        """Slabs between the slab a trip computes and the slab it loads."""
        return self.placement.depth + 1 if self.placement.schedule == "pipe" else 1

    def ahead(self, kiv: Any, loop: "KLoop") -> Any:
        """K offset of the slab the trip loads: `depth + 1` slabs ahead for `pipe`, else 1 (clamped)."""
        return loop.ahead(kiv, self.lookahead)

    def prologue_ahead(self, loop: "KLoop") -> List[Any]:
        """K offsets of the `depth` register slabs the `pipe` prologue loads (slabs 1 .. depth)."""
        b = self.b
        return [
            b.smin(b.const_i32((d + 1) * loop.step), loop.last())
            for d in range(self.placement.depth)
        ]

    def barrier(self) -> None:
        sync_barrier(self.b)

    def simple_trip(
        self,
        loads: Sequence[Thunk],
        reads: Callable[[], Sequence[Thunk]],
        mfmas: Callable[[], Sequence[Thunk]],
        writes: Callable[[], Sequence[Thunk]],
    ) -> None:
        """One `simple` trip. `reads()`, `mfmas()` and `writes()` build their thunks when their
        group starts: the address math stays inside the fenced group."""
        from .sync import priority

        if self.placement.schedule != "simple":
            raise ValueError("simple_trip needs schedule='simple'")
        for t in loads:
            t()
        self._fence()
        for t in reads():
            t()
        if self.placement.prio:
            priority(self.b, self.placement.prio)
        for t in mfmas():
            t()
        if self.placement.prio:
            priority(self.b, 0)
        self._fence()
        for t in writes():
            t()
        self.barrier()

    def _spread(
        self, mfmas: Sequence[Thunk], groups: Sequence[Thunk], first: int, last: int
    ) -> None:
        slots = spread_slots(len(mfmas), len(groups), first, last)
        for n, mfma in enumerate(mfmas):
            mfma()
            for j in slots.get(n, []):
                self._fence(always=True)
                groups[j]()
                self._fence(always=True)

    def pipe_trip(
        self,
        loads: Sequence[Thunk],
        halves: Callable[[], Tuple[Sequence[Thunk], Sequence[Thunk]]],
        writes: Callable[[], Sequence[Thunk]],
        reads: Callable[[], Sequence[Thunk]],
    ) -> None:
        """One `pipe` trip. `halves()` returns the MFMA thunks of K half 0 and K half 1. It,
        `writes()` and `reads()` build their thunks after the loads ran."""
        if self.placement.schedule != "pipe":
            raise ValueError("pipe_trip needs schedule='pipe'")
        for t in loads:
            t()
        self._fence(always=True)
        half0, half1 = halves()
        self._spread(half0, writes(), 1, max(2, len(half0) // 2))
        self._fence(always=True)
        self.barrier()
        self._fence(always=True)
        self._spread(half1, reads(), 0, max(1, len(half1) - 4))


__all__ += ["TwoSlotPlacement", "TwoSlotPipeline"]


# -- attention-forward frames (AICK-3607, F8) -----------------------------------------------------
import contextlib  # noqa: E402

from .sync import Counter, SyncLedger, WaitError  # noqa: E402


@dataclass
class LagRing:
    """The loop frame of the gfx950 attention forward: a ring of `slots` K and V tiles, and a PV that
    runs one trip behind the QK (lag 1).

    Trip `j` reads K of tile `j` (slot `j % slots`) and V of tile `j - 1` (slot `(j + slots - 1) % slots`),
    then loads tile `j + 1` into slot `(j + 1) % slots`. The probabilities `P` of tile `j` go to the next
    trip through the loop carry. The frame:

    1. `prologue`: load tiles `first` and `first + 1`, drain, barrier.
    2. in the loop: `slots_of`, `top` (wait, barrier), the QK and softmax, the PV of the previous tile,
       `bottom` (barrier, load the next tile).
    3. after the loop: `finish` (drain, barrier). It returns the V slot of the last tile for the final PV.

    **tile_groups** lists the DMA groups of one tile as `(ring name, operations per wave)`, the order of
    issue: K first, V second. The loop top needs the group named `need` (K). **keep** is the number of
    operations a trip leaves in flight at its top: the oldest operations of the newest tile that the
    QK does not read. `keep` is a placement decision; `SyncLedger.wait_keeping` proves it is safe.
    """

    ledger: SyncLedger
    tile_groups: Sequence[Tuple[str, int]]
    need: str = "K"
    slots: int = 2
    keep: int = 0

    def __post_init__(self) -> None:
        if self.slots < 2:
            raise ValueError("a lag ring needs at least 2 slots")
        if self.need not in [name for name, _n in self.tile_groups]:
            raise ValueError(
                f"the awaited group {self.need!r} is not a group of a tile"
            )

    # -- slots ------------------------------------------------------------------------------------
    def slot_of(self, b: Any, tile: Any, delta: int = 0) -> Any:
        """`(tile + delta) % slots`."""
        c = b.const_i32
        return b.mod(tile if delta == 0 else b.add(tile, c(delta)), c(self.slots))

    def slots_of(self, b: Any, tile: Any) -> Tuple[Any, Any, Any]:
        """`(current, previous, next)` slots of trip `tile`: K of this trip, V of the previous trip (the
        PV that lags), and the slot the next tile loads into."""
        return (
            self.slot_of(b, tile),
            self.slot_of(b, tile, self.slots - 1),
            self.slot_of(b, tile, 1),
        )

    def issue_tile(self) -> None:
        """Record the DMA groups of one tile in the ledger. Call it where the loads are emitted."""
        for name, ops in self.tile_groups:
            self.ledger.issue(Counter.VM, ops, ring=name)

    # -- frame ------------------------------------------------------------------------------------
    def prologue(self, b: Any, first: Any, load) -> Any:
        """Load tiles `first` and `first + 1` through `load(slot, tile)`, wait for both, barrier. Returns
        the slot of tile `first`."""
        s0, s1 = self.slot_of(b, first), self.slot_of(b, first, 1)
        self.issue_tile()
        load(s0, first)
        self.issue_tile()
        load(s1, b.add(first, b.const_i32(1)))
        self.ledger.drain(b, Counter.VM)
        self.ledger.barrier(b, "bare")
        return s0

    def steady_state(self) -> list:
        """The groups in flight at the top of a trip: what the previous trip left of the tile before,
        and the whole next tile."""
        probe = self.ledger.fork(inherit=False)
        for name, ops in self.tile_groups:
            probe.issue(Counter.VM, ops, ring=name)
        probe.wait_keeping(_Null(), Counter.VM, self.keep, probe.oldest(self.need))
        for name, ops in self.tile_groups:
            probe.issue(Counter.VM, ops, ring=name)
        return [(t.counter, t.ops, t.ring) for t in probe.pending(Counter.VM)]

    @contextlib.contextmanager
    def loop(self):
        """The ledger scope of the loop body: the steady state of the ring."""
        with self.ledger.loop(entry=self.steady_state()):
            yield self

    def top(self, b: Any) -> None:
        """The wait and the barrier at the top of a trip. The wait leaves `keep` operations in flight."""
        self.ledger.wait_keeping(
            b, Counter.VM, self.keep, self.ledger.oldest(self.need)
        )
        self.ledger.barrier(b, "bare")

    def bottom(self, b: Any, tile: Any, nxt: Any, load) -> None:
        """The barrier at the end of a trip (every wave has read the slot it overwrites next), then the
        load of tile `tile + 1` into slot `nxt` (the third value of `slots_of`) through
        `load(slot, tile)`."""
        self.ledger.barrier(b, "bare")
        self.issue_tile()
        load(nxt, b.add(tile, b.const_i32(1)))

    def finish(self, b: Any, end: Any) -> Any:
        """After the loop: drain, barrier. Returns the V slot of the last tile (`end` is the number of
        tiles the loop ran to)."""
        self.ledger.drain(b, Counter.VM)
        self.ledger.barrier(b, "bare")
        return self.slot_of(b, end, self.slots - 1)


class _Null:
    """A builder that drops every call (the ledger simulation emits nothing)."""

    def __getattr__(self, name):
        return lambda *a, **k: None


@dataclass(frozen=True)
class MmaStream:
    """MFMA steps with side work between them (F8): the softmax `exp2` runs in the shadow of the PV MFMA.

    `run` emits, for each step in order, the MFMA (`steps[i]()`), then up to `per_step` side thunks, then the
    scheduling hints of the step. Side thunks that remain after the last step run at the end.
    `per_step_for(steps, side)` is the count that spreads the side work evenly over the steps
    (`ceil(side / steps)`).

    Placement decisions (all default to none):

    **groups** is the `sched_group_barrier` template of one step: `(InstrClass, count)` pairs in order. A
    count of `None` is the number of side thunks the step emitted (at least 1): the population of the step
    follows what the step emits.
    **fence** puts a scheduling fence (`sched_barrier(0)`) before the stream. **priority** raises the wave
    priority (`s_setprio`) before the stream; `finish` drops it to 0.
    """

    per_step: int
    groups: Optional[Sequence[Tuple[Any, Optional[int]]]] = None
    fence: bool = False
    priority: int = 0

    @staticmethod
    def per_step_for(n_steps: int, n_side: int) -> int:
        return -(-n_side // n_steps)

    def run(
        self,
        b: Any,
        steps: Sequence[Callable[[], Any]],
        side: Sequence[Callable[[], Any]],
        setup: Optional[Callable[[], Any]] = None,
    ) -> list:
        """Emit the stream. `setup` runs after the fence and the priority, before the first step (values
        the side work needs, computed inside the scheduling region)."""
        if self.fence:
            sync_fence(b)
        if self.priority:
            sync_priority(b, self.priority)
        if setup is not None:
            setup()
        results, it = [], iter(side)
        for step in steps:
            results.append(step())
            emitted = 0
            for _ in range(self.per_step):
                work = next(it, None)
                if work is None:
                    break
                work()
                emitted += 1
            for cls, count in self.groups or ():
                b.sched_group_barrier(
                    int(cls), max(1, emitted) if count is None else count, 0
                )
        for work in it:
            work()
        return results

    def finish(self, b: Any) -> None:
        """End of the region: drop the priority."""
        if self.priority:
            sync_priority(b, 0)


__all__ += ["LagRing", "MmaStream"]
