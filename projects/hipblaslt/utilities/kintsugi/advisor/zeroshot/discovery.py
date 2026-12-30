# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Share one discovery result between simultaneous callers, and probe in worker processes.

``once`` gives callers that ask for the same result at the same time one computation. The first
computes, the others wait. ``held`` settles the worker count once probes have to run, and
``unrefused`` discards an enumeration during which the guard refused a read.
``Probes`` runs ``coverage``'s probes in spawned processes, each probe whole in one process,
under a library-free guard with the caller's rules. ``matrix_rows`` and ``each`` place results
by position, never by completion order, so the rows are those of a serial enumeration for any
worker count.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import pickle  # nosec B403 - only checks that an error can cross to the parent
import shutil
import signal
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

# How often a caller that waits (for another caller's result, or for a probe) reports to its
# progress callback, which is also where a cancelled job stops.
WAIT_NOTICE_S = 30.0
STOP_WAIT_S = 10.0  # the most a stopped pool waits for what its probes had started to be gone
# What a kind of shared result checks, as a waiting caller is told.
CHECKED = {"matrix": "data types", "variants": "problem-type variants"}

_FLIGHTS = {}  # (kind, key) -> the computation running for it
_FLIGHTS_LOCK = threading.Lock()


class _Flight:
    def __init__(self):
        self.owner = threading.get_ident()
        self.done = threading.Event()
        self.error = None


def once(kind, memo, key, compute, progress=None, shared=()):
    """``memo[key]``, computed once for every caller that asks while it is being computed.

    The first caller runs ``compute`` and stores its value; callers that arrive meanwhile wait
    for it and report to ``progress`` every ``WAIT_NOTICE_S``. An error of a ``shared`` type
    is the answer of every waiter too; after any other failure (a cancelled job, say) a waiter
    computes for itself. ``kind`` names the result in the flight table and in the messages.
    """
    name = (kind, key)
    while True:
        with _FLIGHTS_LOCK:
            if key in memo:
                return memo[key]
            flight = _FLIGHTS.get(name)
            first = flight is None
            if first:
                flight = _FLIGHTS[name] = _Flight()
        if first:
            try:
                value = compute()
                with _FLIGHTS_LOCK:
                    memo[key] = value
                return value
            except BaseException as error:
                flight.error = error
                raise
            finally:
                with _FLIGHTS_LOCK:
                    del _FLIGHTS[name]
                flight.done.set()
        if flight.owner == threading.get_ident():
            return compute()  # a nested call by the producer must not wait for itself
        waited = 0
        while True:
            if progress:
                progress(
                    f"waiting for another request's support check of {key} "
                    f"({CHECKED.get(kind, kind)})" + (f" ({waited:.0f} s)" if waited else "")
                )
            if flight.done.wait(WAIT_NOTICE_S):
                break
            waited += WAIT_NOTICE_S
        if shared and isinstance(flight.error, shared):
            raise type(flight.error)(*flight.error.args)


@contextlib.contextmanager
def held(workers):
    """The worker count of one enumeration. That is ``workers`` itself or, if it is callable,
    what the context manager it returns yields. A budget passes its slot claim this way, so that
    CPU slots are held only while probes run, and a memoized or cached result takes none."""
    if callable(workers):
        with workers() as count:
            yield count
    else:
        yield workers


def unrefused(compute, what):
    """``compute()``, or CoverageError if the guard active here refused a read meanwhile.

    A probe turns a refused read into a verdict like any other failure of its own, so the rows
    of such an enumeration are not TensileLite's answer. The refusal may be another thread's.
    Either way the session's audit is not clean."""
    from . import coverage, guard

    active = guard.active()
    before = len(active.violations) if active is not None else 0
    value = compute()
    if active is not None and len(active.violations) > before:
        refused = active.violations[before].get("path")
        raise coverage.CoverageError(
            f"the file-read guard refused a read while the {what} was enumerated: {refused}"
        )
    return value


_REPORTED = {"events": 0, "paths": 0, "violations": 0}  # what this process's parent has counted


class _Refusals(list):
    """A probe process's refused reads, also written to its journal as they happen, so they
    outlive a process that dies or is stopped before it reports them."""

    def __init__(self, journal):
        super().__init__()
        self.journal = journal

    def append(self, refusal):
        super().append(refusal)
        self.journal.write(json.dumps(refusal, default=str) + "\n")
        self.journal.flush()


def _start(rules, journals, setup, args):
    """A probe process's first call. It makes the process CPU only and the leader of its own
    process group, guards it until it exits with its refusals journalled under ``journals``,
    then runs ``setup``."""
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    if hasattr(os, "setpgid"):
        os.setpgid(0, 0)  # whatever a probe starts joins the group, and is stopped with it
    from . import guard

    # Opened before the guard starts and written through the handle, so the guard audits no
    # open of it.
    journal = open(os.path.join(journals, f"{os.getpid()}.jsonl"), "a", encoding="utf-8")
    journal.write(json.dumps({"started": os.getpid()}) + "\n")
    journal.flush()
    active = guard.LibraryFree.recorded(*rules) if rules else guard.LibraryFree()
    active.violations = _Refusals(journal)
    active.__enter__()
    if setup is not None:
        setup(*args)


def _probe(function, args):
    """In a probe process, ``(value, error, audit)`` of one probe, where ``audit`` is what the
    process's guard checked since its previous probe."""
    from . import guard

    value = error = None
    try:
        value = function(*args)
    except (Exception, SystemExit) as caught:  # raised again in the parent, after the audit
        error = caught
        try:
            pickle.loads(pickle.dumps(caught))  # nosec B301 - bytes made on this line
        except Exception:  # noqa: BLE001 - an error that cannot cross is described instead
            error = RuntimeError(f"{type(caught).__name__}: {caught}"[:2000])
    active = guard.active()
    paths = list(active.accessed)  # insertion order, so the new ones are the tail
    audit = {
        "pid": os.getpid(),
        "events": active.events - _REPORTED["events"],
        "paths": paths[_REPORTED["paths"] :],
        "violations": active.violations[_REPORTED["violations"] :],
    }
    _REPORTED.update(events=active.events, paths=len(paths), violations=len(active.violations))
    return value, error, audit


def adopt_preflight(arch, scorer):
    """In a probe process, adopt the scorer answer of the parent's ``coverage.preflight``. A probe
    reads a missing answer as "scorer available", which a new process must not assume."""
    from . import coverage

    if scorer is not None:
        coverage._SCORER[arch] = scorer


def _entry(refusal):
    """A refusal as one text, the same for a journal's line and for the result that reports
    it. The pool tells by it which journal entries have reached the audit."""
    return json.dumps(refusal, sort_keys=True, default=str)


class Probes:
    """Up to ``workers`` spawned processes that run probes for one enumeration.

    Each process is CPU-only and guarded from its start to its exit, with the rules of the
    guard active here (the default rules without one), and runs ``setup(*args)`` first, the
    place to hand over what the parent already found. ``result`` counts what a process's guard
    checked in the guard active here, so the session's audit covers the probe processes; a
    read a process was refused is journalled as it happens and counted even if the process
    never reports. Leaving the block waits for the processes; leaving it on an error first
    kills each one with everything it started. If the pool's own close fails, the journals
    are still read and removed once its processes have ended; while one of them may still
    write, they are kept and the audit says so.
    The processes are spawned, so a script that probes this way needs the ``__main__`` guard.
    """

    def __init__(self, workers, setup=None, args=()):
        import multiprocessing

        from . import guard

        self.guard = guard.active()
        rules = (self.guard.denied, self.guard.allowed) if self.guard is not None else None
        self.journals = tempfile.mkdtemp(prefix="kintsugi-probes-")
        try:
            self.pool = ProcessPoolExecutor(
                max_workers=max(1, int(workers)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_start,
                initargs=(rules, self.journals, setup, tuple(args)),
            )
        except BaseException:
            with contextlib.suppress(OSError):
                os.rmdir(self.journals)  # still empty, as no process was started
            raise
        self.unread = set()  # futures whose audit is not counted yet
        self.counted = {}  # pid -> the refusals of the process its results brought into the audit

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        from . import coverage

        # The processes that write the journals, known before the pool is asked to close.
        writers = list((getattr(self.pool, "_processes", None) or {}).values())
        if kind is None:
            try:
                self.pool.shutdown(wait=True)
            except BaseException:
                self._unclosed(writers)
                raise
            self._close(complete=True)
            return False
        try:
            self._stop()
            # What the abandoned probes that did finish checked still belongs in the audit.
            for future in list(self.unread):
                if future.done() and not future.cancelled() and future.exception() is None:
                    self._count(future)
        except BaseException:
            self._unclosed(writers)
            raise
        self._close(complete=False)
        if issubclass(kind, BrokenProcessPool):
            raise coverage.ProbeDied(
                f"a discovery probe process died before answering: {error}"[:400]
            ) from None
        return False

    def _stop(self):
        """Drop the queued probes, kill each process with everything it started, and wait."""
        groups = []
        for process in list((getattr(self.pool, "_processes", None) or {}).values()):
            if not process.is_alive():
                continue
            try:
                os.killpg(process.pid, signal.SIGKILL)  # it leads its own group (``_start``)
                groups.append(process.pid)
            except (AttributeError, OSError):  # no process groups, or not a leader yet
                process.kill()  # terminate() is a request, and one that ignored it would live on
        # A process killed while it sends a result leaves the executor's thread reading the
        # rest of a message that never comes, for as long as a process holds the writing
        # end of that pipe, and this one does. Given up here, the read ends with the last
        # of the pool's processes, and the pool can close.
        with contextlib.suppress(AttributeError, OSError):  # an executor without that pipe
            self.pool._result_queue._writer.close()
        # With its processes gone the pool is broken, so it fails what is queued and joins them.
        self.pool.shutdown(wait=True, cancel_futures=True)
        from . import budget

        deadline = time.monotonic() + STOP_WAIT_S
        for group in groups:  # what a probe had started is gone once its group is empty
            while time.monotonic() < deadline:
                try:
                    os.killpg(group, 0)
                except OSError:
                    break
                if budget.group_ended(group):  # what is left has exited, and nobody reaps it
                    break
                time.sleep(0.02)

    def _unclosed(self, writers):
        """Called after the pool's own close, its stop, or the counting of its finished probes
        raised. Closes the journals if every process that writes them has ended. If one may
        still write, they are kept where they are and the audit says so, because what that
        process is refused after they are read and removed would be lost. What goes wrong here
        does not replace the error that led here."""
        with contextlib.suppress(Exception):
            try:
                ended = not any(process.is_alive() for process in writers)
            except Exception:  # noqa: BLE001 - a process that cannot be asked has not ended
                ended = False
            if ended or self.guard is None:  # without a guard nothing counts them
                self._close(complete=False)
            else:
                for process in writers:
                    if process.pid:
                        self.guard.absorb(process.pid, 0, [], [], complete=False)
                reason = "a probe process may still write its journal: the journals are kept"
                kept = {"event": "journal", "path": self.journals, "reason": reason}
                self.guard.absorb(0, 0, [], [kept])

    def _close(self, complete):
        """Count the refusals the journals hold that no result brought into the audit, each
        once, note for each process that started whether its audit is ``complete``, and remove
        the journals. A journal that cannot be read, and an entry that is no process's
        journal, counts as a refusal unless every result was read. If counting itself fails,
        the journals stay."""
        unreadable = {"event": "journal", "path": None, "reason": "an unreadable journal entry"}
        try:
            for name in sorted(os.listdir(self.journals)):
                try:
                    pid, refusals = int(name.partition(".")[0]), []
                except ValueError:  # not a journal of this pool; the others are still read
                    if self.guard is not None and not complete:
                        odd = dict(unreadable, path=os.path.join(self.journals, name))
                        self.guard.absorb(0, 0, [], [odd])
                    continue
                with open(os.path.join(self.journals, name), encoding="utf-8") as journal:
                    for line in journal.read().splitlines()[1:]:
                        try:
                            refusals.append(dict(json.loads(line)))
                        except (ValueError, TypeError):  # cut off while a refusal was written
                            refusals.append(dict(unreadable))
                if self.guard is not None:
                    # Matched by what they say, not by their place. Results come in any order.
                    reached, late = collections.Counter(self.counted.get(pid, ())), []
                    for refusal in refusals:
                        entry = _entry(refusal)
                        if reached[entry]:
                            reached[entry] -= 1
                        else:
                            late.append(refusal)
                    self.guard.absorb(pid, 0, [], late, complete=complete)
        except OSError:
            if self.guard is not None and not complete:
                self.guard.absorb(0, 0, [], [dict(unreadable, path=self.journals)])
        shutil.rmtree(self.journals, ignore_errors=True)

    def submit(self, function, *args):
        """Queue ``function(*args)`` as one probe; read its future with ``result``."""
        future = self.pool.submit(_probe, function, args)
        self.unread.add(future)
        return future

    def _count(self, future):
        """``(value, error, violations)`` of a finished probe, its audit counted here."""
        value, error, audit = future.result()
        self.unread.discard(future)
        pid, refused = audit["pid"], audit["violations"]
        if self.guard is not None:
            self.guard.absorb(**audit)
        # Booked once they are in the audit. What is not booked is read from the journal.
        self.counted.setdefault(pid, collections.Counter()).update(map(_entry, refused))
        return value, error, refused

    def result(self, future):
        """The value of a probe (its error raised here), once its process's audit is counted.
        CoverageError if the process's guard refused a path, as the probe read a kernel library."""
        from . import coverage

        value, error, violations = self._count(future)
        if violations:
            refused = "; ".join(str(v.get("path")) for v in violations[:2])
            raise coverage.CoverageError(
                f"a discovery probe process tried to read an existing kernel library: {refused}"
            )
        if error is not None:
            raise error
        return value


def each(workers, function, calls, setup=None, args=(), tick=None):
    """``[function(*call) for call in calls]``, each call one probe in a worker process.

    ``tick(done, total)`` is called as each call ends and every ``WAIT_NOTICE_S`` while none
    does; an error it raises (a cancelled job) stops the processes."""
    calls = list(calls)
    if not calls:
        return []
    with Probes(min(workers, len(calls)), setup, args) as pool:
        futures = [pool.submit(function, *call) for call in calls]
        values, pending = {}, set(futures)
        while pending:
            for future in wait(pending, WAIT_NOTICE_S, return_when=FIRST_COMPLETED).done:
                pending.discard(future)
                values[future] = pool.result(future)
            if tick is not None:
                tick(len(futures) - len(pending), len(futures))
        return [values[future] for future in futures]


def matrix_rows(arch, workers, scorer, progress=None):
    """``coverage``'s matrix rows of ``arch`` after its preflight, probed in ``workers``
    processes. ``scorer`` is the preflight's scorer answer, handed to each of them.

    At most ``workers`` probes are out at once. A type's other layouts go out as soon as its
    NN verdict is in, ahead of the NN probes not yet started; a layout-independent verdict
    needs none. Rows are assembled in table order, each from its verdicts in layout order.
    """
    from . import coverage

    labels = list(coverage.candidates())
    verdicts = {label: {} for label in labels}
    left = dict.fromkeys(labels, 1)  # probes of the label not yet answered
    ready = collections.deque((label, "NN", None) for label in labels)
    running, finished = {}, 0
    with Probes(workers, adopt_preflight, (arch, scorer)) as pool:
        while ready or running:
            while ready and len(running) < workers:
                label, layout, nn = ready.popleft()
                if nn is None:
                    if progress:
                        progress(f"checking TensileLite support for {label} on {arch}")
                    future = pool.submit(coverage.probe, arch, label, layout)
                else:
                    # The serial enumeration's rule, with what it would call here.
                    future = pool.submit(
                        coverage._other_layout,
                        coverage._inherited(label),
                        coverage.probe,
                        arch,
                        label,
                        layout,
                        nn,
                    )
                running[future] = (label, layout)
            done = wait(running, WAIT_NOTICE_S, return_when=FIRST_COMPLETED).done
            if not done and progress:  # also where a cancelled job stops the probes
                progress(
                    f"checking TensileLite support on {arch}: {finished} of {len(labels)} "
                    "data types done"
                )
            for future in done:
                label, layout = running.pop(future)
                verdict = verdicts[label][layout] = pool.result(future)
                left[label] -= 1
                if layout == "NN":
                    others = coverage.layouts(label)[1:]
                    if verdict.get("layout_independent"):
                        verdicts[label].update({o: dict(verdict, layout=o) for o in others})
                    else:
                        left[label] += len(others)
                        ready.extendleft((label, o, verdict) for o in reversed(others))
                if not left[label]:
                    finished += 1
                    if progress:
                        progress(
                            f"checked TensileLite support for {label} on {arch} "
                            f"({finished} of {len(labels)})"
                        )
    return [
        coverage._row(
            label, {layout: verdicts[label][layout] for layout in coverage.layouts(label)}
        )
        for label in labels
    ]
