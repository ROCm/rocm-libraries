# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Rank a sweep's kernels in two rounds, with one device drain per chunk.

:class:`~benchmarks.common.early_stop.EarlyStop` times every kernel the same
way -- warmup launches, then a timed loop -- and each of those is its own
synchronous round trip: :func:`rocke.runtime.time_launches` syncs the device,
records a pair of events, waits on the second and drains the stream. On a
sweep whose kernels run for tens of microseconds those drains, not the
kernels, are the clock. This module times a whole chunk of kernels between two
drains instead, and spends the full warmup/iters protocol only on the few
candidates that could still rank.

The protocol
------------

**Round 1, the probe.** Every candidate runs ``probe_warmup`` warmup launches
and ``probe_iters`` timed ones, all queued on one stream with no host sync in
between; a pair of HIP events brackets each candidate's timed launches and the
chunk is drained once at the end. Only the best ``finalists`` candidates are
carried forward, held with their bound launches so round 2 reloads nothing.

**Round 2, the measurement.** The finalists are timed exactly as the
per-kernel path does, with the caller's full ``warmup`` and ``iters``. Every
reported number comes from that round: a probe time ranks a candidate, it
never describes one.

Why the probe still warms up
----------------------------

Two cold effects sit on a first launch, and they need different answers.

*Per kernel*: the first launch of a code object faults its instructions in and
allocates its scratch. That cost lands on whichever launch goes first, so each
candidate gets ``probe_warmup`` launches of its own before its events are
recorded. The probe is cheap because it drops the **syncs**, not the warmup.

*Per device*: clocks ramp over the first few milliseconds of sustained work.
No per-candidate warmup can cover that one -- it penalises whoever is measured
first rather than whoever is slow, and in a sweep that is simply whoever the
cache listed first. :func:`prime_device` runs one candidate enough times to
bring the clocks up before the first measured chunk, and the chunk drains are
too short for them to fall back.

What is left is sampling noise on a one- or two-launch measurement, which is
why the cut is deliberately loose: the probe only has to get a candidate into
the top ``finalists``, not to rank it there.

Timing the finalists like hipDNN
--------------------------------

Round 2 has two protocols, chosen by ``timing``. ``block`` is
:func:`rocke.runtime.time_launches`: ``iters`` launches back to back between
one event pair, averaged. ``staged`` (the default) is what hipDNN's
``dnn-benchmark`` does by default, and what a number compared against hipDNN
or MIOpen has to be:
every call is its own sample, a start/stop event pair around one call queued
behind a host-released stall (:func:`rocke.runtime.time_launches_staged`), and
the reported time is the median. The span holds no host submission, but it
does hold the fixed device cost of one event pair around a single call: a
back-to-back loop amortises it away, while hipDNN's timing (and MIOpen's,
where it records events around a launch) pays it on every call. On small
kernels that fixed cost is a large share of the time, so the two protocols
must not be compared with each other.

Only round 2 changes. The probe stays a batched block measurement either way:
it only orders the candidates, and the event cost is the same constant on all
of them, so it does not change which reach the finalists. Staged samples drain
the device after every call, so the clocks the priming brought up are allowed
to settle between samples -- deliberately, as dnn-benchmark does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

# Candidates timed between two device drains. The chunk bounds three things at
# once: the HIP events live at any moment (two per candidate), how long the
# shared output buffer stays in flight, and the blast radius of a kernel that
# faults -- a chunk that raises is re-timed one candidate at a time so the
# failure is charged to the one that caused it.
DEFAULT_CHUNK = 128

# Launches issued before a case's first measured chunk; see "Per device" above.
DEFAULT_PRIMER = 50

# Candidates carried from the probe into the full-fidelity round. They are held
# with their bound launches, so this also bounds what stays bound at once.
DEFAULT_FINALISTS = 64

# The probe's own protocol. One warmup launch covers the per-kernel cold cost;
# two timed launches cost little more and halve the sampling noise.
DEFAULT_PROBE_WARMUP = 1
DEFAULT_PROBE_ITERS = 2

#: How a reported time is measured; see "Timing the finalists like hipDNN"
#: above. The sweeps' ``--timing`` flag picks one for every reported number,
#: ranked or not (:meth:`benchmarks.common.early_stop.EarlyStop.measure`).
TIMINGS = ("block", "staged", "hcbatch")
DEFAULT_TIMING = "staged"
#: The protocol of :func:`rocke.runtime.time_launches`, and of every result
#: recorded before the choice existed.
BLOCK_TIMING = "block"


def apply_hip_device_flags(flags: Optional[int]) -> None:
    """``hipSetDeviceFlags(flags)`` before the process creates its HIP context
    (1 spin, 2 yield, 4 blocking sync); ``None`` leaves HIP's default.

    HIP's default host wait spins a CPU core; on a device whose CPU and GPU
    share one power budget, that spin takes power the GPU clock does not get.
    Staged timing waits on the host after every sample, so it pays it on every
    call. A harness setting of the benchmark process, not a kernel knob: it is
    taken from the command line (:func:`add_hip_device_flags_arg`), and timings
    compare only with timings taken under the same flags.
    """
    if flags is None:
        return
    import ctypes

    from rocke.runtime import hip_module

    rc = hip_module._resolve_hip().hipSetDeviceFlags(ctypes.c_uint(flags))
    print(f"[timing] hipSetDeviceFlags({flags}) -> {rc}", flush=True)


def add_hip_device_flags_arg(parser) -> None:
    """Add ``--hip-device-flags N`` (read by :func:`apply_hip_device_flags`)."""
    parser.add_argument(
        "--hip-device-flags",
        type=lambda v: int(v, 0),
        default=None,
        metavar="N",
        help="hipSetDeviceFlags(N) before the HIP context is created: 1 spin, "
        "2 yield, 4 blocking sync (default: HIP's own, a spin-wait that keeps a "
        "CPU core busy). Compare timings only with timings taken under the "
        "same flags",
    )


def add_timing_arg(parser) -> None:
    """Add ``--timing`` to a sweep's parser."""
    parser.add_argument(
        "--timing",
        choices=TIMINGS,
        default=DEFAULT_TIMING,
        help="how every reported time is measured. staged: each launch its "
        "own stalled event pair, median of --iters -- what hipDNN's "
        "dnn-benchmark measures, so the numbers compare with hipDNN and "
        "MIOpen. block: --iters launches back to back between one event "
        "pair, averaged. Early stopping and the --fast-rank probe still rank "
        f"with block launches (default: {DEFAULT_TIMING})",
    )


@dataclass
class Ranked:
    """What the ranking measured for one candidate.

    ``probe_ms`` is set for every candidate that ran at all; ``ms`` only for a
    finalist, and it is the number to report. ``failed`` marks a candidate
    whose launch raised -- its ``probe_ms`` is meaningless and it never ranks.
    ``passed`` is what the caller's finalist hook returned (``None`` when it
    did not check).
    """

    index: int
    probe_ms: Optional[float] = None
    ms: Optional[float] = None
    passed: Optional[bool] = None
    failed: bool = False

    @property
    def is_finalist(self) -> bool:
        return self.ms is not None


def prime_device(
    run: Callable[[], None], *, launches: int = DEFAULT_PRIMER, stream: int = 0
) -> None:
    """Bring the device's clocks up before the first measured chunk.

    ``run`` is any candidate's bound launch -- the ramp is a property of the
    device, not of the kernel, so which one does the priming does not matter.
    """
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.launcher import no_fence

    if launches <= 0:
        return
    with no_fence():
        for _ in range(int(launches)):
            run()
    synchronize_and_release(stream)


def _time_chunk(
    runs: Sequence[Callable[[], None]],
    *,
    warmup: int,
    iters: int,
    stream: int,
) -> List[float]:
    """Time every callable in ``runs`` between one pair of device drains.

    The launches are queued in order on one stream, so same-stream FIFO makes
    each candidate's event pair bracket exactly its own timed launches. Only
    the last event is waited on.

    Raises whatever a launch raises, after draining: the queued launches are
    fire-and-forget, so the caller must not free their buffers until the
    device is idle.
    """
    from rocke.runtime import resolve_stream
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import no_fence

    rt = Runtime()
    resolved = resolve_stream(stream)
    events = [(rt.event(), rt.event()) for _ in runs]
    try:
        with no_fence():
            for run, (start, end) in zip(runs, events):
                for _ in range(warmup):
                    run()
                start.record(stream=resolved)
                for _ in range(iters):
                    run()
                end.record(stream=resolved)
            events[-1][1].synchronize()
            out = [start.elapsed_to(end) / iters for start, end in events]
    except Exception as exc:  # noqa: BLE001 - re-raised after the drain
        _drain_after_failure(rt, exc)
        _destroy(events)
        raise
    _destroy(events)
    rt.wait_stream(resolved)
    return out


def _destroy(events) -> None:
    for start, end in events:
        start.destroy()
        end.destroy()


def _drain_after_failure(rt, exc: BaseException) -> None:
    """Drain the device after a chunk raised, before ``exc`` propagates.

    Mirrors :func:`rocke.runtime.launcher._drain_after_failure`: a drain that
    fails is not raised, because the exception worth seeing is the launch
    error, not the drain that the same faulted kernel broke.
    """
    try:
        rt.sync()
    except Exception as drain_exc:  # noqa: BLE001 - reported on ``exc`` instead
        add_note = getattr(exc, "add_note", None)
        if add_note is not None:
            add_note(f"draining the device after this error also failed: {drain_exc}")


def _time_one_by_one(
    runs: Sequence[Callable[[], None]],
    *,
    warmup: int,
    iters: int,
    stream: int,
) -> List[Optional[float]]:
    """Fall back to one drain per candidate, to attribute a chunk's failure."""
    from rocke.runtime import synchronize_and_release, time_launches
    from rocke.runtime.hip_module import HipError

    out: List[Optional[float]] = []
    for run in runs:
        try:
            out.append(time_launches(run, warmup=warmup, iters=iters, stream=stream))
        except (HipError, RuntimeError):
            # The launch raised; time_launches drained before it did, but a
            # failed drain is not what it reports, so drain again -- a drain
            # that fails here ends the sweep rather than letting the caller
            # free buffers a queued kernel still uses.
            synchronize_and_release(stream)
            out.append(None)
    return out


def time_batch(
    runs: Sequence[Callable[[], None]],
    *,
    warmup: int,
    iters: int,
    stream: int = 0,
    chunk: int = DEFAULT_CHUNK,
) -> List[Optional[float]]:
    """Per-candidate times from ``runs``, one device drain per ``chunk``.

    ``None`` for a candidate whose launch raised. A chunk that raises is
    re-timed one candidate at a time: the chunk's event pairs are all past the
    failure point, so none of its times can be trusted or attributed.
    """
    from rocke.runtime.hip_module import HipError

    out: List[Optional[float]] = []
    for start in range(0, len(runs), max(1, chunk)):
        part = runs[start : start + max(1, chunk)]
        try:
            out.extend(_time_chunk(part, warmup=warmup, iters=iters, stream=stream))
        except (HipError, RuntimeError):
            out.extend(
                _time_one_by_one(part, warmup=warmup, iters=iters, stream=stream)
            )
    return out


# hcbatch: a batched sustained-timing protocol: --warmup launches, HCBATCH_WARMUP_MS of warm-up batches, then batches until
# HCBATCH_BENCH_MS of GPU time and --iters launches have run; each batch is about HCBATCH_BATCH_MS of
# back-to-back launches between its own event pair, the next batch is queued before the current one
# is waited on, and the result is the median batch's time per launch.
HCBATCH_WARMUP_MS = 200.0
HCBATCH_BENCH_MS = 300.0
HCBATCH_BATCH_MS = 5.0


def time_launches_hcbatch(
    run: Callable[[], None], *, warmup: int = 0, iters: int = 10, stream: int = 0
) -> float:
    """Median per-launch time of ``run`` over ~5 ms batches."""
    from statistics import median

    from rocke.runtime import resolve_stream
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import no_fence

    rt = Runtime()
    resolved = resolve_stream(stream)
    live = []

    def queue(n):
        start, end = rt.event(), rt.event()
        live.append((start, end))
        start.record(stream=resolved)
        for _ in range(n):
            run()
        end.record(stream=resolved)
        return start, end, n

    try:
        with no_fence():
            for _ in range(int(warmup)):
                run()
            warm_ms = bench_ms = 0.0
            launches = 0
            samples: List[float] = []
            n = 1
            pending = queue(n)
            while True:
                nxt = queue(n)
                start, end, k = pending
                end.synchronize()
                ms = start.elapsed_to(end)
                per = ms / k
                if warm_ms < HCBATCH_WARMUP_MS:
                    warm_ms += ms
                else:
                    bench_ms += ms
                    launches += k
                    samples.append(per)
                    if bench_ms >= HCBATCH_BENCH_MS and launches >= int(iters):
                        break
                n = max(1, int(round(HCBATCH_BATCH_MS / max(per, 1e-6))))
                pending = nxt
            rt.sync()
    except Exception as exc:  # noqa: BLE001 - re-raised after the drain
        _drain_after_failure(rt, exc)
        _destroy(live)
        raise
    _destroy(live)
    rt.wait_stream(resolved)
    return median(samples)


def _time_each_hcbatch(runs, *, warmup, iters, stream) -> List[Optional[float]]:
    """:func:`time_launches_hcbatch` per candidate; ``None`` for one whose launch raised."""
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import HipError

    out: List[Optional[float]] = []
    for run in runs:
        try:
            out.append(
                time_launches_hcbatch(run, warmup=warmup, iters=iters, stream=stream)
            )
        except (HipError, RuntimeError):
            synchronize_and_release(stream)
            out.append(None)
    return out


def time_batch_staged(
    runs: Sequence[Callable[[], None]],
    *,
    warmup: int,
    iters: int,
    stream: int = 0,
) -> List[Optional[float]]:
    """Per-candidate median of ``iters`` stalled single-call samples.

    Every sample is :func:`rocke.runtime.time_launches_staged`'s: a start/stop
    event pair around one call, queued behind a stall the host releases once
    the call is enqueued. ``warmup`` samples of each candidate are discarded.
    The process's shared gate serves every candidate.

    ``None`` for a candidate whose launch raised, and for one whose call
    blocked the host on the stalled stream (the watchdog had to release it, so
    the sample holds host time); the second is reported, as it means the bound
    launch synchronizes when it should not.

    The gate itself (``hipStreamWaitValue32`` support) is checked once, before
    any candidate is timed: a device that lacks it would otherwise fail every
    candidate the same way, one caught exception at a time, and the case would
    report no winner with nothing in the log to say why. Raises rather than
    silently falling back to :func:`time_batch` (block timing): a silent
    fallback would still report these rows as ``timing: staged``, and resume
    or merge would then compare block averages against real staged medians --
    the mix :data:`TIMINGS`-by-row is meant to keep apart.
    """
    from statistics import median

    from rocke.runtime.hip_module import HipError
    from rocke.runtime.stall_gate import (
        StallTimeout,
        default_gate,
        time_launches_staged,
    )

    try:
        default_gate()
    except HipError as e:
        raise HipError(
            f"{e}; this device cannot be timed with --timing staged, rerun "
            f"with --timing block"
        ) from e

    out: List[Optional[float]] = []
    for i, run in enumerate(runs):
        try:
            samples = time_launches_staged(
                run, warmup=warmup, iters=iters, stream=stream
            )
        except StallTimeout as e:
            print(f"  [staged] finalist {i}: {e}; not ranked", flush=True)
            out.append(None)
            continue
        except (HipError, RuntimeError):
            # time_launches_staged drained before raising.
            out.append(None)
            continue
        out.append(median(samples) if samples else None)
    return out


def balanced_orders(n: int) -> List[List[int]]:
    """Visiting orders of a Williams design for ``n`` candidates: ``n`` rows for an
    even ``n``, ``2 n`` (the rows and their reverses) for an odd one. Every row
    holds every candidate once and, over all rows, each ordered pair of distinct
    candidates is adjacent equally often."""
    if n <= 1:
        return [[0] * n]
    first, lo, hi = [0], 1, n - 1
    while len(first) < n:
        first.append(lo)
        lo += 1
        if len(first) < n:
            first.append(hi)
            hi -= 1
    rows = [[(x + r) % n for x in first] for r in range(n)]
    return rows if n % 2 == 0 else rows + [row[::-1] for row in rows]


def time_interleaved_staged(
    runs: Sequence[Callable[[], None]],
    *,
    rounds: int,
    iters: int,
    warmup: int = 1,
    stream: int = 0,
    order: str = "rotate",
) -> List[Optional[float]]:
    """Per-candidate median of staged samples taken in interleaved rounds.

    Staged samples drain the device after every call, so the clock state each
    sample starts from drifts over a session -- in steps that last a few
    hundred samples (a small kernel's per-call median moves noticeably
    between two blocks of ten samples with no change in between). Timing the
    candidates one block after another, as :func:`time_batch_staged` does,
    turns that drift into a ranking lottery between close candidates. Here
    every round visits every candidate once (``warmup`` discarded samples,
    then ``iters`` kept ones), the visiting order rotated each round, so each
    candidate sees the same clock states; the result is the median of its
    ``rounds * iters`` kept samples. ``None`` for a candidate that failed.

    ``order="balanced"`` visits the candidates in the rows of a Williams design
    instead of rotations (:func:`balanced_orders`): a rotation keeps each
    candidate's predecessor fixed, so a candidate that always follows one that
    leaves the caches or the clock in another state carries that offset in every
    round; over a whole cycle of the design every candidate follows every other
    one equally often.
    """
    from statistics import median

    from rocke.runtime.hip_module import HipError
    from rocke.runtime.stall_gate import StallTimeout, time_launches_staged

    n = len(runs)
    samples: List[Optional[list]] = [[] for _ in range(n)]
    if order not in ("rotate", "balanced"):
        raise ValueError(f"order {order!r}: rotate | balanced")
    rows = balanced_orders(n) if order == "balanced" else None
    for r in range(max(1, int(rounds))):
        shift = r % max(1, n)
        for j in range(n):
            i = rows[r % len(rows)][j] if rows else (j + shift) % n
            if samples[i] is None:
                continue
            try:
                samples[i].extend(
                    time_launches_staged(
                        runs[i], warmup=warmup, iters=iters, stream=stream
                    )
                )
            except (StallTimeout, HipError, RuntimeError) as e:
                print(f"  [interleaved] candidate {i}: {e}; not ranked", flush=True)
                samples[i] = None
    return [median(s) if s else None for s in samples]


def rank(
    n: int,
    make_run: Callable[[int], Optional[Callable[[], None]]],
    *,
    warmup: int,
    iters: int,
    probe_warmup: int = DEFAULT_PROBE_WARMUP,
    probe_iters: int = DEFAULT_PROBE_ITERS,
    finalists: int = DEFAULT_FINALISTS,
    chunk: int = DEFAULT_CHUNK,
    primer: int = DEFAULT_PRIMER,
    stream: int = 0,
    on_probe: Optional[Callable[[Ranked], None]] = None,
    on_finalist: Optional[Callable[[int, Callable[[], None]], Optional[bool]]] = None,
    on_drop: Optional[Callable[[int], None]] = None,
    held_bytes: Optional[Callable[[], int]] = None,
    chunk_bytes: int = 0,
    timing: str = DEFAULT_TIMING,
    recheck: int = 0,
    recheck_rounds: int = 5,
    recheck_iters: int = 4,
    recheck_window: float = 0.0,
    reprobe: int = 0,
    interleave: int = 0,
    reprobe_staged: bool = False,
) -> List[Ranked]:
    """Probe all ``n`` candidates, then time the best ``finalists`` in full.

    ``make_run(i)`` binds candidate ``i``'s launch, or returns ``None`` when it
    cannot be loaded at all; it is called once per candidate, during the probe,
    and the finalists' callables are kept so nothing is bound twice.

    ``on_probe`` is called with each candidate's :class:`Ranked` as its probe
    result lands, so a long case can report progress. ``on_finalist(i, run)``
    runs just before a finalist is timed -- the hook the caller verifies in --
    and a ``False`` return times the candidate anyway (so its row still carries
    a number) but keeps it from being reported as the best.

    ``on_drop(i)`` is called for every candidate whose launch this function
    will not call again: one that failed, and one the probe ranked out. A
    caller whose bind allocates device scratch frees it there -- the probe
    holds a candidate's launch for as long as it could still rank, which is
    longer than a serial sweep holds it and is why the scratch has to be
    accounted for rather than freed before the next bind.

    ``held_bytes`` and ``chunk_bytes`` bound that scratch. When both are set,
    the chunk being bound is closed as soon as ``held_bytes()`` -- the device
    memory the caller is holding for this ranking, retained finalists included
    -- passes ``chunk_bytes``. A candidate whose own scratch is over the budget
    gets a chunk to itself, which is what a serial sweep would have done with
    it anyway. ``chunk`` still caps the count.

    The finalists' scratch is still held when this returns -- they were timed
    with it -- so the caller frees that along with the rest of the case.

    ``timing`` picks round 2's protocol (:data:`TIMINGS`): ``block`` times the
    finalists with :func:`time_batch`, ``staged`` with
    :func:`time_batch_staged`, so ``ms`` is then a median of single-call
    samples. The probe is the same either way.

    ``reprobe`` (opt-in): after the probe, the best ``reprobe`` candidates by
    probe time are probed once more in reverse order and keep the lower of
    their two probe times (a dropped candidate is bound again). With
    ``reprobe_staged`` the second probe is staged samples instead (one visit,
    1 discarded + max(2, probe_iters) kept, median), which replace the block
    probe; candidates outside the re-probed pool cannot become finalists.
    ``interleave`` (opt-in, staged): round 2 times the finalists with
    :func:`time_interleaved_staged` over ``interleave`` rounds instead of one
    block each.

    ``recheck`` (opt-in, staged timing only): after round 2, the best
    ``recheck`` finalists that passed (and, with ``recheck_window`` > 0, are
    within that fraction of the best round-2 time) are timed again with
    :func:`time_interleaved_staged` (``recheck_rounds`` x ``recheck_iters``
    samples each, interleaved) and their ``ms`` becomes that median. The other
    finalists' ``ms`` is scaled by the median ratio (recheck / round 2) of the
    rechecked ones, so the whole table is on one clock footing and a finalist
    left out of the recheck cannot win on a lucky round-2 block.

    Returns one :class:`Ranked` per candidate, in candidate order.
    """
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}, got {timing!r}")
    results = [Ranked(index=i) for i in range(n)]
    # The finalists' bound launches, kept alive from the probe. A launch holds
    # its packed kernargs and its kernel handle, so keeping it is what makes
    # round 2 free; the dict is capped at ``finalists`` so a case with tens of
    # thousands of candidates still only ever holds that many.
    kept: dict = {}
    primed = False

    def drop(i: int) -> None:
        kept.pop(i, None)
        if on_drop is not None:
            on_drop(i)

    def trim() -> None:
        """Keep only the best ``finalists`` of everything probed so far."""
        if len(kept) <= finalists:
            return
        ordered = sorted(kept, key=lambda i: results[i].probe_ms)
        for i in ordered[finalists:]:
            drop(i)

    def probe_pass(
        indices, combine_min=False, staged_probe=False, trim_each=True
    ) -> None:
        nonlocal primed
        pos = 0
        while pos < len(indices):
            runs = []
            live = []
            # Bind until the chunk is full by count, or until the caller is
            # holding more device scratch than it wants to; a chunk always
            # takes at least one candidate so an oversized one cannot stall
            # the walk.
            while pos < len(indices) and len(runs) < max(1, chunk):
                i = indices[pos]
                pos += 1
                run = kept.get(i)
                if run is None:
                    run = make_run(i)
                if run is None:
                    results[i].failed = True
                    drop(i)
                    if on_probe is not None:
                        on_probe(results[i])
                    continue
                runs.append(run)
                live.append(i)
                if (
                    chunk_bytes
                    and held_bytes is not None
                    and held_bytes() > chunk_bytes
                ):
                    break
            if not runs:
                continue
            if not primed:
                prime_device(runs[0], launches=primer, stream=stream)
                primed = True
            if staged_probe:
                times = time_interleaved_staged(
                    runs, rounds=1, iters=max(2, probe_iters), warmup=1, stream=stream
                )
            else:
                times = time_batch(
                    runs,
                    warmup=probe_warmup,
                    iters=probe_iters,
                    stream=stream,
                    chunk=chunk,
                )
            for i, run, ms in zip(live, runs, times):
                if ms is None:
                    results[i].failed = True
                else:
                    old = results[i].probe_ms
                    results[i].probe_ms = (
                        min(old, ms) if combine_min and old is not None else ms
                    )
                    kept[i] = run
                if on_probe is not None:
                    on_probe(results[i])
            # Trim to the best ``finalists`` as we go, so a candidate that
            # cannot rank gives its launch -- and the caller its scratch --
            # back at the end of the chunk that measured it rather than at
            # the end of the case.
            if trim_each:
                trim()
            for i in live:
                if results[i].failed:
                    drop(i)

    probe_pass(list(range(n)))
    if reprobe:
        # Second probe of the best ``reprobe`` (by their first probe), in
        # reverse order -- a candidate's chunk neighbours and its place in
        # the chunk change -- each keeping the lower of its two probes. A
        # one-shot probe is noisy enough (on a sub-millisecond kernel) to leave
        # the true best outside ``finalists``; the noise is one-sided (a
        # probe is slowed by its neighbours, never sped up), hence the min.
        pool = sorted(
            (r.index for r in results if r.probe_ms is not None and not r.failed),
            key=lambda i: results[i].probe_ms,
        )[: int(reprobe)]
        if reprobe_staged:
            # The pool re-probed with staged samples (the protocol round 2
            # reports), which replace the block probe; everything outside the
            # pool is out, so the two scales never compete. Those are dropped
            # before the pass, and the pass does not trim: until it ends the
            # pool still mixes staged and block probe times.
            inpool = set(pool)
            for i in [i for i in kept if i not in inpool]:
                drop(i)
            probe_pass(pool, staged_probe=True, trim_each=False)
            trim()
            how = "with staged samples"
        else:
            probe_pass(pool[::-1], combine_min=True)
            how = "in reverse order (min of two)"
        print(f"  reprobe: {len(pool)} best probes re-probed {how}", flush=True)

    # Round 2. The finalists are verified first and then timed as one batch.
    # In block timing a candidate's timed launches start right after the
    # previous one's, so the clocks that the priming brought up never fall
    # back between them; staged timing drains after every sample, as hipDNN's
    # does (see the module docstring).
    order = sorted(kept, key=lambda i: results[i].probe_ms)
    if on_finalist is not None:
        for i in order:
            # A kernel that fails here is still timed, so its row carries a
            # number; the caller reads ``passed`` and keeps it from ranking.
            results[i].passed = on_finalist(i, kept[i])
    finals = [kept[i] for i in order]
    if timing == "staged" and interleave:
        # Opt-in: every finalist sees the same clock states (see
        # time_interleaved_staged); ceil(iters / interleave) kept samples per
        # visit, one discarded warmup sample per visit.
        times = time_interleaved_staged(
            finals,
            rounds=interleave,
            iters=max(1, -(-iters // interleave)),
            warmup=1,
            stream=stream,
        )
    elif timing == "staged":
        times = time_batch_staged(finals, warmup=warmup, iters=iters, stream=stream)
    elif timing == "hcbatch":
        times = _time_each_hcbatch(finals, warmup=warmup, iters=iters, stream=stream)
    else:
        times = time_batch(
            finals, warmup=warmup, iters=iters, stream=stream, chunk=chunk
        )
    for i, ms in zip(order, times):
        if ms is None:
            results[i].failed = True
        else:
            results[i].ms = ms
    if recheck and timing == "staged":
        _recheck(
            results,
            kept,
            recheck,
            recheck_rounds,
            recheck_iters,
            recheck_window,
            stream,
        )
    return results


def _recheck(results, kept, n, rounds, iters, window, stream) -> None:
    """The ``recheck`` step of :func:`rank` (see there)."""
    from statistics import median

    ok = sorted(
        (r for r in results if r.ms is not None and r.passed is not False),
        key=lambda r: r.ms,
    )
    if len(ok) < 2:
        return
    best = ok[0].ms
    pick = [r for r in ok[: max(2, n)] if not window or r.ms <= best * (1.0 + window)]
    if len(pick) < 2:
        return
    times = time_interleaved_staged(
        [kept[r.index] for r in pick], rounds=rounds, iters=iters, stream=stream
    )
    ratios = []
    for r, ms in zip(pick, times):
        if ms is None:
            r.failed = True
            r.ms = None
            continue
        ratios.append(ms / r.ms)
        r.ms = ms
    print(
        f"  recheck: {len(pick)} finalist(s) re-timed in {rounds} interleaved "
        f"rounds x {iters} staged samples",
        flush=True,
    )
    if ratios:
        scale = median(ratios)
        done = {r.index for r in pick}
        for r in results:
            if r.ms is not None and r.index not in done:
                r.ms *= scale
