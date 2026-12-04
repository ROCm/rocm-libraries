# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sync atoms (A5): tokens, waits derived from issue order, barrier, fence, priority (AICK-3607, WP4).

A kernel that issues memory operations the compiler does not track (an LDS-DMA load writes LDS, not a
register) must write `s_waitcnt vmcnt(N)` by hand. `N` is the number of operations that may still be in
flight. A wrong `N` is a race, and a too-small `N` is a stall. Both are silent.

`SyncLedger` derives `N`. The kernel issues groups of operations and gets a `Token` for each group. To
wait for a group, the kernel passes its token to `wait`. The ledger counts the operations of the same
counter issued after that group and emits the `s_waitcnt`. The counters complete in issue order on the
legacy wait model (gfx9), so this count is exact.

A loop body runs many times but the builder emits it once. `SyncLedger.loop()` treats the body as one
trip of a steady state: the groups in flight when the body ends must have the same shape (counter, ring,
size, order) as the groups in flight when the body starts. A prologue that issues too few groups fails
this check at build time.

`audit_ring_waits` reads a built kernel and checks each hand-written `vmcnt` wait in a loop against the
derived count. It assumes the ring rule: each trip issues one group and waits for the oldest group.

Free functions for kernels without a ledger: `barrier`, `fence`, `priority`.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "Counter",
    "Token",
    "SyncLedger",
    "WaitError",
    "barrier",
    "fence",
    "priority",
    "counter_limits",
    "audit_ring_waits",
    "RingWaitFinding",
]

# lgkmcnt is 4 bits on the legacy (gfx9) wait model. `ArchTarget` carries only `vmcnt_bits`.
_LEGACY_LGKMCNT_BITS = 4


class Counter(Enum):
    """The hardware counter that tracks a group of operations."""

    VM = "vmcnt"  # global and buffer loads and stores, LDS-DMA loads
    LGKM = "lgkmcnt"  # LDS reads and writes, scalar memory loads


class WaitError(ValueError):
    """A wait the ledger cannot derive or the hardware cannot encode."""


def counter_limits(target: Any) -> Dict[Counter, int]:
    """The largest wait value each counter can encode on `target` (an `ArchTarget` or a gfx name)."""
    from ..core.arch import ArchTarget

    if isinstance(target, str):
        target = ArchTarget.from_gfx(target)
    if target.waitcnt_model != "legacy":
        raise WaitError(
            f"{target.gfx} uses the {target.waitcnt_model!r} wait model; SyncLedger supports only "
            "the legacy (gfx9) model"
        )
    return {
        Counter.VM: (1 << target.vmcnt_bits) - 1,
        Counter.LGKM: (1 << _LEGACY_LGKMCNT_BITS) - 1,
    }


@dataclass(frozen=True)
class Token:
    """One issued group. `serial` is the issue position; `ring` names the stream the group belongs to."""

    counter: Counter
    serial: int
    ops: int
    ring: str = ""
    ordered: bool = True


@dataclass
class _Shape:
    counter: Counter
    ring: str
    ops: int
    ordered: bool


@dataclass
class SyncLedger:
    """Issue order of the groups in flight, per counter. One ledger per kernel (per wave program).

    **target** is an `ArchTarget` or a gfx name. It gives the counter limits.
    """

    target: Any
    _pending: List[Token] = field(default_factory=list)
    _serial: int = 0
    _limits: Dict[Counter, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._limits = counter_limits(self.target)

    # -- issue ------------------------------------------------------------------------------------
    def issue(
        self, counter: Counter, ops: int, *, ring: str = "", ordered: bool = True
    ) -> Token:
        """Record a group of `ops` operations on `counter`. Call it where the IR issues them.

        `ordered=False` marks a group that can complete out of order (scalar memory loads on lgkmcnt).
        A wait on a counter with such a group in flight must drain the counter.
        """
        if ops < 0:
            raise WaitError(f"a group has at least 0 operations, got {ops}")
        token = Token(counter, self._serial, ops, ring, ordered)
        self._serial += 1
        if ops:
            self._pending.append(token)
        return token

    # -- query ------------------------------------------------------------------------------------
    def pending(self, counter: Counter, ring: Optional[str] = None) -> List[Token]:
        return [
            t
            for t in self._pending
            if t.counter is counter and (ring is None or t.ring == ring)
        ]

    def oldest(self, ring: str) -> Token:
        """The oldest group of `ring` still in flight."""
        for t in self._pending:
            if t.ring == ring:
                return t
        raise WaitError(f"no group of ring {ring!r} is in flight")

    def wait_counts(self, *tokens: Token) -> Dict[Counter, int]:
        """The `s_waitcnt` value per counter that completes every group in `tokens`. Emits nothing.

        A counter with no group to wait for is absent from the result.
        """
        out: Dict[Counter, int] = {}
        for counter in Counter:
            wanted = [t for t in tokens if t.counter is counter]
            pend = self.pending(counter)
            live = [t for t in wanted if t in pend]
            if not live:
                continue
            newest = max(t.serial for t in live)
            after = [t for t in pend if t.serial > newest]
            if any(not t.ordered for t in pend):
                value = 0  # out-of-order completion: only a full drain is exact
            else:
                value = sum(t.ops for t in after)
            limit = self._limits[counter]
            if value > limit:
                raise WaitError(
                    f"{counter.value}({value}) exceeds the {limit} the counter can encode: "
                    f"{len(after)} groups ({value} ops) were issued after the awaited group"
                )
            out[counter] = value
        return out

    # -- emit -------------------------------------------------------------------------------------
    def wait(self, b: Any, *tokens: Token) -> Dict[Counter, int]:
        """Emit the `s_waitcnt` that completes `tokens`, and retire the completed groups.

        Emits nothing when no awaited group is in flight. Returns the emitted values.
        """
        counts = self.wait_counts(*tokens)
        if counts:
            b.s_waitcnt(
                vmcnt=counts.get(Counter.VM, -1), lgkmcnt=counts.get(Counter.LGKM, -1)
            )
            self._retire(counts)
        return counts

    def drain(self, b: Any, counter: Counter) -> Dict[Counter, int]:
        """Wait for every group of `counter` in flight."""
        return self.wait(b, *self.pending(counter))

    def barrier(self, b: Any, kind: str = "lds") -> None:
        """A workgroup barrier. `kind="lds"` drains lgkmcnt first (`sync_lds_only`); `"all"` drains both."""
        barrier(b, kind)
        drained = [Counter.LGKM] if kind == "lds" else list(Counter)
        self._pending = [t for t in self._pending if t.counter not in drained]

    def _retire(self, counts: Dict[Counter, int]) -> None:
        for counter, value in counts.items():
            pend = self.pending(counter)
            keep, left = [], value
            for t in reversed(pend):  # the newest `value` operations stay in flight
                if left >= t.ops:
                    keep.append(t)
                    left -= t.ops
                else:
                    break
            self._pending = [
                t for t in self._pending if t.counter is not counter or t in keep
            ]

    # -- loops ------------------------------------------------------------------------------------
    def _shape(self) -> List[_Shape]:
        return [_Shape(t.counter, t.ring, t.ops, t.ordered) for t in self._pending]

    @contextlib.contextmanager
    def loop(self) -> Iterator["SyncLedger"]:
        """Mark the body of a loop. The groups in flight at the end must match the start in shape."""
        start = self._shape()
        yield self
        end = self._shape()
        if start != end:

            def show(shape: Sequence[_Shape]) -> str:
                return (
                    ", ".join(
                        f"{s.ring or '?'}:{s.counter.value}x{s.ops}" for s in shape
                    )
                    or "nothing"
                )

            raise WaitError(
                "the loop is not a steady state: in flight at the start of the body "
                f"[{show(start)}], at the end [{show(end)}]. The prologue issued a different number "
                "of groups than one trip leaves in flight"
            )


# -- free functions -------------------------------------------------------------------------------
def barrier(b: Any, kind: str = "lds") -> None:
    """Workgroup barrier. `"lds"`: `s_waitcnt lgkmcnt(0)` + `s_barrier`. `"all"`: also `vmcnt(0)`."""
    if kind == "lds":
        b.sync_lds_only()
    elif kind == "all":
        b.sync()
    else:
        raise ValueError(f"barrier kind must be 'lds' or 'all', got {kind!r}")


def fence(b: Any) -> None:
    """A scheduling fence: the compiler moves no instruction across it (`sched_barrier(0)`)."""
    b.sched_barrier(0)


def priority(b: Any, level: int) -> None:
    """Set the wave priority (`s_setprio`). Level 0 to 3."""
    if not 0 <= level <= 3:
        raise ValueError(f"priority level must be in [0, 3], got {level}")
    b.s_setprio(level)


# -- audit of hand-written waits ------------------------------------------------------------------
_VM_OPS = (
    "tile.async_buffer_load_lds",
    "tile.async_buffer_load_lds_addr",
)


@dataclass(frozen=True)
class RingWaitFinding:
    """One hand-written `vmcnt` wait in a loop, and the count the ring rule derives for it."""

    loop: str
    written: int
    derived: Optional[int]
    prologue_ops: int
    trip_ops: int
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.derived is not None and self.written == self.derived


def _count(ops: Sequence[Any], names: Tuple[str, ...]) -> int:
    n = 0
    for op in ops:
        if op.name in names:
            n += 1
        for region in op.regions:
            # Both branches of an scf.if: a wave issues at most one of them. The DMA kernels put
            # the issue in the then-branch only, so the sum is the count of the issuing wave.
            n += _count(region.ops, names)
    return n


def audit_ring_waits(kernel: Any) -> List[RingWaitFinding]:
    """Check each `s_waitcnt vmcnt(N)` at the top of a loop that issues LDS-DMA loads.

    The ring rule: the operations before the loop form the prologue groups; each trip issues one group
    of `trip_ops` operations and waits for the oldest group. Then the derived count is
    `prologue_ops - trip_ops` plus the operations the body issues before the wait, and the loop is a
    steady state only when `prologue_ops` is a multiple of `trip_ops`.

    The prologue counts the DMA operations issued since the last full `vmcnt` drain before the loop.
    """
    out: List[RingWaitFinding] = []

    def walk(ops: Sequence[Any], issued: int) -> int:
        for op in ops:
            if op.name in _VM_OPS:
                issued += 1
            elif op.name == "tile.s_waitcnt" and op.attrs.get("vmcnt", -1) == 0:
                issued = 0
            elif op.name == "scf.for" and op.regions:
                body = op.regions[0].ops
                trip = _count(body, _VM_OPS)
                before, wait = 0, None
                for inner in body:
                    if (
                        inner.name == "tile.s_waitcnt"
                        and inner.attrs.get("vmcnt", -1) >= 0
                    ):
                        wait = inner.attrs["vmcnt"]
                        break
                    before += _count([inner], _VM_OPS)
                if wait is not None and trip:
                    note, derived = "", None
                    if issued % trip:
                        note = f"prologue {issued} ops is not a whole number of {trip}-op groups"
                    elif issued < trip:
                        note = "the prologue issues no whole group: the first trip reads an unissued slab"
                    else:
                        derived = issued - trip + before
                    out.append(
                        RingWaitFinding(
                            str(op.attrs.get("iv", "loop")).lstrip("%"),
                            wait,
                            derived,
                            issued,
                            trip,
                            note,
                        )
                    )
                elif wait is not None:
                    out.append(
                        RingWaitFinding(
                            str(op.attrs.get("iv", "loop")).lstrip("%"),
                            wait,
                            None,
                            issued,
                            0,
                            "the loop issues no DMA operation: the wait is not a ring wait",
                        )
                    )
                issued = walk(body, issued) if not trip else issued
            elif op.regions:
                for region in op.regions:
                    issued = walk(region.ops, issued)
        return issued

    walk(kernel.body.ops, 0)
    return out
