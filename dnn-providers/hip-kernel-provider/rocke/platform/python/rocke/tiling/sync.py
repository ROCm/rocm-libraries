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

A derived count above the counter width (63 for `vmcnt` on gfx9) is clamped to the width. The clamped
wait is stronger: it also waits for some operations of a newer group, so it is never a race, only a
small stall. The ledger records each clamp in `SyncLedger.clamps`.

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
    # (counter, derived value, emitted value) for every wait clamped to the counter width.
    clamps: List[Tuple[Counter, int, int]] = field(default_factory=list)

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

        A counter with no group to wait for is absent from the result. A value above the counter
        width is clamped to the width (a stronger wait); `derived_counts` gives the value before.
        """
        return {
            counter: min(value, self._limits[counter])
            for counter, value in self.derived_counts(*tokens).items()
        }

    def derived_counts(self, *tokens: Token) -> Dict[Counter, int]:
        """As `wait_counts`, before the clamp to the counter width."""
        out: Dict[Counter, int] = {}
        for counter in Counter:
            wanted = [t for t in tokens if t.counter is counter]
            pend = self.pending(counter)
            # A group that a wait cut keeps its serial and loses operations: match by serial.
            in_flight = {t.serial for t in pend}
            live = [t for t in wanted if t.serial in in_flight]
            if not live:
                continue
            newest = max(t.serial for t in live)
            after = [t for t in pend if t.serial > newest]
            if any(not t.ordered for t in pend):
                value = 0  # out-of-order completion: only a full drain is exact
            else:
                value = sum(t.ops for t in after)
            out[counter] = value
        return out

    # -- emit -------------------------------------------------------------------------------------
    def wait(self, b: Any, *tokens: Token) -> Dict[Counter, int]:
        """Emit the `s_waitcnt` that completes `tokens`, and retire the completed groups.

        Emits nothing when no awaited group is in flight. Returns the emitted values.
        """
        derived = self.derived_counts(*tokens)
        counts = self.wait_counts(*tokens)
        for counter, value in derived.items():
            if value != counts[counter]:
                self.clamps.append((counter, value, counts[counter]))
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
        """A workgroup barrier. `kind="lds"` drains lgkmcnt first (`sync_lds_only`); `"all"` drains both;
        `"bare"` is `s_barrier` alone and drains nothing."""
        barrier(b, kind)
        drained = {"lds": [Counter.LGKM], "all": list(Counter), "bare": []}[kind]
        self._pending = [t for t in self._pending if t.counter not in drained]

    def wait_keeping(
        self, b: Any, counter: Counter, keep: int, *required: Token
    ) -> Dict[Counter, int]:
        """Emit `s_waitcnt` that leaves at most `keep` operations of `counter` in flight, after proving that
        `required` is complete by then.

        `keep` is a placement decision: a larger value leaves more loads in flight (less stall), a smaller
        value waits for more. The ledger derives the largest safe value from the issue order. A `keep`
        above it is a race: the call raises `WaitError`. A `keep` at or below it is safe. Emits nothing
        when no `required` group is in flight. Retires the groups that complete; a group that the wait cuts
        keeps only the operations still in flight.
        """
        if keep < 0:
            raise WaitError(f"keep must be at least 0, got {keep}")
        other = [t for t in required if t.counter is not counter]
        if other:
            raise WaitError(
                f"the awaited group is of counter {other[0].counter.value}, not {counter.value}"
            )
        derived = self.derived_counts(*required).get(counter)
        if derived is None:
            return {}
        if keep > derived:
            raise WaitError(
                f"wait of {counter.value}({keep}) does not complete the awaited group: the issue order "
                f"allows at most {derived}"
            )
        value = min(keep, self._limits[counter])
        if (
            value != keep
        ):  # above the counter width: a stronger wait, recorded as for `wait`
            self.clamps.append((counter, keep, value))
        b.s_waitcnt(**{counter.value: value})
        self._retire_keeping(counter, value)
        return {counter: value}

    def _retire_keeping(self, counter: Counter, keep: int) -> None:
        kept: List[Token] = []
        left = keep
        for t in reversed(
            self.pending(counter)
        ):  # the newest `keep` operations stay in flight
            if left <= 0:
                break
            if t.ops <= left:
                kept.append(t)
                left -= t.ops
            else:  # the wait cuts this group: only `left` of its operations are in flight
                kept.append(Token(t.counter, t.serial, left, t.ring, t.ordered))
                left = 0
        self._pending = [t for t in self._pending if t.counter is not counter] + kept[
            ::-1
        ]
        self._pending.sort(key=lambda t: t.serial)

    def _retire(self, counts: Dict[Counter, int]) -> None:
        for counter, value in counts.items():
            pend = self.pending(counter)
            keep, left = [], value
            for t in reversed(pend):  # the newest `value` operations may stay in flight
                if left <= 0:
                    break
                # A clamped wait can end inside a group: part of it may be in flight, so keep it.
                keep.append(t)
                left -= t.ops
            self._pending = [
                t for t in self._pending if t.counter is not counter or t in keep
            ]

    # -- wave programs ----------------------------------------------------------------------------
    def fork(self, inherit: bool = True) -> "SyncLedger":
        """A ledger for another wave program that branches off here (for example, one of two wave
        groups). `inherit=False`: that program issued none of the groups in flight, so it starts
        empty. The serial numbers continue from the parent, so a child's tokens never equal the
        parent's. Two sibling forks number their tokens alike: pass a token only to the ledger
        that issued it. `clamps` starts empty.
        """
        new = SyncLedger(self.target)
        new._serial = self._serial
        if inherit:
            new._pending = list(self._pending)
        return new

    # -- loops ------------------------------------------------------------------------------------
    def _shape(self) -> List[_Shape]:
        return [_Shape(t.counter, t.ring, t.ops, t.ordered) for t in self._pending]

    @contextlib.contextmanager
    def loop(
        self, entry: Optional[Sequence[Tuple[Counter, int, str]]] = None
    ) -> Iterator["SyncLedger"]:
        """Mark the body of a loop. The groups in flight at the end must match the start in shape.

        **entry** lists the groups `(counter, ops, ring)` in flight at the top of a trip, oldest first,
        when a loop leaves some in flight between trips (a wait that keeps a few operations). The
        prologue then has fewer in flight than the steady state, which is safe: a wait derived for the
        steady state also holds for the first trip. After the loop the ledger holds the groups in flight
        at the end of a trip.
        """
        if entry is not None:
            counters = {counter for counter, _ops, _ring in entry}
            held = [
                t for t in self._pending if t.counter not in counters or not t.ordered
            ]
            if held:
                raise WaitError(
                    f"the loop entry omits groups in flight before the loop ({held[0].counter.value}, "
                    f"{held[0].ring or '?'}): drain them first"
                )
            for counter in counters:
                before = sum(t.ops for t in self.pending(counter))
                steady = sum(ops for c, ops, _ring in entry if c is counter)
                if before > steady:
                    raise WaitError(
                        f"{before} {counter.value} operations are in flight before the loop, the steady "
                        f"state holds {steady}: the entry must cover what the prologue leaves"
                    )
            self._pending = []
            for counter, ops, ring in entry:
                self.issue(counter, ops, ring=ring)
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
    """Workgroup barrier. `"lds"`: `s_waitcnt lgkmcnt(0)` + `s_barrier`. `"all"`: also `vmcnt(0)`.
    `"bare"`: `s_barrier` alone (no wait; the kernel has drained what it needs)."""
    if kind == "lds":
        b.sync_lds_only()
    elif kind == "all":
        b.sync()
    elif kind == "bare":
        b.s_barrier_bare()
    else:
        raise ValueError(f"barrier kind must be 'lds', 'all' or 'bare', got {kind!r}")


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
    """One hand-written `vmcnt` wait in a loop, and the count the ring rule derives for it.

    `derived` is `None` when the audit cannot check the wait; `note` gives the reason.
    `prologue_ops` is the number of DMA operations in flight when the loop starts (`None`: unknown).
    """

    loop: str
    written: int
    derived: Optional[int]
    prologue_ops: Optional[int]
    trip_ops: int
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.derived is not None and self.written == self.derived

    @property
    def checked(self) -> bool:
        return self.derived is not None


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


def _vm_wait(op: Any) -> Optional[int]:
    if op.name == "tile.s_waitcnt" and op.attrs.get("vmcnt", -1) >= 0:
        return int(op.attrs["vmcnt"])
    return None


def _nested_waits(ops: Sequence[Any]) -> List[int]:
    out: List[int] = []
    for op in ops:
        for region in op.regions:
            for inner in region.ops:
                n = _vm_wait(inner)
                if n is not None:
                    out.append(n)
            out += _nested_waits(region.ops)
    return out


def _cap(issued: Optional[int], n: int) -> Optional[int]:
    """In-flight count after `s_waitcnt vmcnt(n)`."""
    if issued is None:
        return 0 if n == 0 else None
    return min(issued, n)


def audit_ring_waits(kernel: Any) -> List[RingWaitFinding]:
    """Check the hand-written `s_waitcnt vmcnt(N)` waits of the loops that issue LDS-DMA loads.

    The ring rule. A loop body with `w` top-level `vmcnt` waits issues `trip_ops` DMA operations per
    trip, as `w` groups of `trip_ops / w` operations. Each wait waits for the oldest group in flight.
    So the derived value of a wait is the number of operations in flight at the wait minus one group.
    The count in flight at the loop start comes from the code before the loop: every DMA operation
    adds one, every `vmcnt(N)` wait caps the count at `N`. Each branch of an `scf.if` starts from the
    same count; after the `scf.if` the count is the larger one (the issuing wave).

    The audit does not check (`derived=None`, with a note):
    - a wait inside a branch of the loop body,
    - a loop whose trip does not split into equal groups,
    - a loop whose start count is unknown (an earlier loop issues DMA operations without a wait),
    - a wait in a loop without DMA operations.
    """
    out: List[RingWaitFinding] = []

    def unchecked(name, written, issued, trip, note):
        out.append(RingWaitFinding(name, written, None, issued, trip, note))

    def loop(op: Any, issued: Optional[int]) -> Optional[int]:
        name = str(op.attrs.get("iv", "loop")).lstrip("%")
        body = op.regions[0].ops
        trip = _count(body, _VM_OPS)
        top = [n for n in (_vm_wait(x) for x in body) if n is not None]
        nested = _nested_waits(body)
        if not trip:
            for n in top + nested:
                unchecked(
                    name,
                    n,
                    issued,
                    0,
                    "the loop issues no DMA operation: not a ring wait",
                )
            for n in top + nested:
                issued = _cap(issued, n)
            return issued
        if not top:
            for n in nested:
                unchecked(
                    name, n, issued, trip, "a wait inside a branch of the loop body"
                )
            return None  # the trip count is unknown, so the count in flight after the loop is too
        for n in nested:
            unchecked(name, n, issued, trip, "a wait inside a branch of the loop body")
        if trip % len(top):
            for n in top:
                unchecked(
                    name,
                    n,
                    issued,
                    trip,
                    f"{trip} ops per trip do not split into {len(top)} equal groups",
                )
            return None
        group = trip // len(top)
        if issued is None:
            for n in top:
                unchecked(
                    name,
                    n,
                    None,
                    trip,
                    "the DMA operations in flight at the loop start are unknown",
                )
            return None
        state = issued
        for x in body:
            n = _vm_wait(x)
            if n is None:
                state += _count([x], _VM_OPS)
                continue
            if state < group:
                out.append(
                    RingWaitFinding(
                        name,
                        n,
                        None,
                        issued,
                        trip,
                        f"{state} ops in flight, less than one {group}-op group: the trip waits for a group "
                        "that was never issued",
                    )
                )
                state = _cap(state, n)
                continue
            note = (
                ""
                if state % group == 0
                else f"{state} ops in flight is not a whole number of {group}-op groups"
            )
            out.append(RingWaitFinding(name, n, state - group, issued, trip, note))
            state -= group
        return issued if nested == [] else None

    def walk(ops: Sequence[Any], issued: Optional[int]) -> Optional[int]:
        for op in ops:
            if op.name in _VM_OPS:
                issued = None if issued is None else issued + 1
            elif _vm_wait(op) is not None:
                issued = _cap(issued, _vm_wait(op))
            elif op.name == "scf.for" and op.regions:
                issued = loop(op, issued)
            elif op.regions:
                results = [walk(region.ops, issued) for region in op.regions]
                issued = None if any(r is None for r in results) else max(results)
        return issued

    walk(kernel.body.ops, 0)
    return out
