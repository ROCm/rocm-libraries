# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``mx.matrix``'s pool of probe processes. What every process that answered read is counted
in the guard of the process that asked, however the listing ends.

The pool is a stand-in that runs each probe at once in this process, without the session
guard as a spawned process is, and keeps a probe's error in its future as a process pool
does. The probes are stand-ins for ``mx._compute``; ``mx._pooled`` is the real one. CPU only.
"""

import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import coverage, guard, mx

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator

ARCH = "gfx950"
BROKE = "the probe broke"


class Late(Future):
    """The job of a process that answers a moment after the caller first waits for it; that
    wait is interrupted, as by a signal to the caller alone."""

    def __init__(self, deliver):
        super().__init__()
        self.interrupted = False
        self.timer = threading.Timer(0.05, deliver, [self])

    def result(self, timeout=None):
        if not self.interrupted:
            self.interrupted = True
            self.timer.start()
            raise KeyboardInterrupt
        return super().result(timeout)


class Pending(Future):
    """The job of a process that is still probing, so every wait for it is interrupted."""

    def result(self, timeout=None):
        raise KeyboardInterrupt

    def exception(self, timeout=None):
        raise KeyboardInterrupt


class Pool(fakes.Pool):
    """``fakes.Pool`` with the answers of a process pool. A probe runs without the guard of
    the process that asked, and its error is its future's. The job of a label of ``late`` is
    a ``Late`` one, that of a label of ``pending`` a ``Pending`` one."""

    late = ()
    pending = ()
    waited = []  # the Late jobs of the test, for it to end their timers

    def submit(self, function, *args):
        if args[1] in Pool.pending:
            return Pending()
        active = guard._STATE["guard"]
        guard._STATE["guard"] = None
        try:
            answer, deliver = function(*args), Future.set_result
        except Exception as error:  # noqa: BLE001 - whatever the probe raised is its answer
            answer, deliver = error, Future.set_exception
        finally:
            guard._STATE["guard"] = active
        if args[1] in Pool.late:
            Pool.waited.append(Late(lambda future: deliver(future, answer)))
            return Pool.waited[-1]
        future = Future()
        deliver(future, answer)
        return future


@pytest.fixture
def pooled(tmp_path, monkeypatch):
    """Three MX labels that no listing holds, probed in the stand-in pool under a session
    guard that denies ``denied`` and allows ``notes``.

    ``run(probe, progress=None)`` lists them with ``probe`` in place of ``mx._compute`` and
    returns the error the listing ended in and the session guard. ``refused(name)`` reads a
    denied file. The guard's PermissionError leaves the probe unless the probe catches it.
    """
    denied = tmp_path / "denied"
    denied.mkdir()
    for name in ("library", "first", "second", "third"):
        (denied / f"{name}.yaml").write_text("Solutions: []\n")
    notes = tmp_path / "notes.txt"
    notes.write_text("read by a probe\n")
    labels = mx.labels()[:3]
    monkeypatch.setattr(mx, "_MATRIX", {})
    monkeypatch.setattr(mx, "_load", lambda arch, label: None)
    monkeypatch.setattr(mx, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(Pool, "late", ())
    monkeypatch.setattr(Pool, "pending", ())
    monkeypatch.setattr(Pool, "waited", [])
    # ``_pooled`` sets the device variable and the cache directory of its process, which is
    # this one, so both are put back after the test.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)

    def refused(name):
        open(denied / name).close()

    def run(probe, progress=None):
        monkeypatch.setattr(mx, "_compute", probe)
        with fakes.session(tmp_path) as active:
            with pytest.raises(BaseException) as caught:  # noqa: PT011 - each test says which
                mx.matrix(ARCH, only=labels, workers=2, progress=progress)
        return caught.value, active

    yield SimpleNamespace(labels=labels, denied=denied, notes=notes, refused=refused, run=run)
    for job in Pool.waited:
        if job.interrupted:
            job.timer.join()


def paths(active):
    return [violation["path"] for violation in active.violations]


def reported(said, labels):
    """The label each progress line names, in the order of the lines, whatever their words."""
    named = [[word for word in line.split() if word in labels] for line in said]
    assert all(len(words) == 1 for words in named), said
    return [words[0] for words in named]


def reads_and_is_refused(pooled, refused):
    """A probe that reads the notes and, for a label of ``refused``, first the denied file
    named there, turning the guard's refusal into a verdict of its own as a real probe does."""

    def probe(arch, label):
        if label in refused:
            try:
                pooled.refused(refused[label])
            except PermissionError:
                pass
        open(pooled.notes).close()
        return [], {}

    return probe


@needs_generator
def test_the_refusal_of_a_probe_process_is_counted_after_the_error_of_an_earlier_one(pooled):
    first, second, third = pooled.labels

    def probe(arch, label):
        if label == first:
            raise RuntimeError(BROKE)
        if label == second:
            pooled.refused("library.yaml")  # the guard's PermissionError ends this probe
        open(pooled.notes).close()
        return [], {}

    error, active = pooled.run(probe)
    # What the processes after the failed one read is in the session's audit.
    assert paths(active) == [str(pooled.denied / "library.yaml")]
    assert active.accessed[str(pooled.denied / "library.yaml")] == 1
    assert active.accessed[str(pooled.notes)] == 1
    # The listing ends in the first failure in label order.
    assert type(error) is RuntimeError and str(error) == BROKE


@needs_generator
def test_every_refused_probe_process_is_counted_and_the_first_is_the_error(pooled):
    first, second, third = pooled.labels
    turned = reads_and_is_refused(pooled, {third: "third.yaml"})

    def probe(arch, label):
        if label == third:
            return turned(arch, label)
        pooled.refused("first.yaml" if label == first else "second.yaml")

    error, active = pooled.run(probe)
    assert paths(active) == [str(pooled.denied / f"{n}.yaml") for n in ("first", "second", "third")]
    assert active.accessed[str(pooled.notes)] == 1
    # The error is the first refused probe's. It names that label and the path it was refused.
    assert type(error) is coverage.CoverageError
    assert first in str(error).split() and second not in str(error).split()
    assert str(error).endswith(str(pooled.denied / "first.yaml"))


@needs_generator
def test_the_error_of_a_probe_process_is_raised_once_the_others_are_counted(pooled):
    first, second, third = pooled.labels
    turned = reads_and_is_refused(pooled, {third: "third.yaml"})

    def probe(arch, label):
        if label == second:
            raise RuntimeError(BROKE)
        return turned(arch, label)

    said = []
    error, active = pooled.run(probe, said.append)
    assert paths(active) == [str(pooled.denied / "third.yaml")]
    assert active.accessed[str(pooled.notes)] == 2  # of the first process and of the third
    # The error is the failed process's own, and the listing reported the labels before it.
    assert type(error) is RuntimeError and str(error) == BROKE
    assert reported(said, pooled.labels) == [first]


@needs_generator
def test_a_cancelled_listing_counts_the_processes_that_were_still_probing(pooled):
    first, second, third = pooled.labels
    said = []

    def cancelled(message):
        said.append(message)
        raise Cancelled("the job was cancelled")

    error, active = pooled.run(reads_and_is_refused(pooled, {third: "third.yaml"}), cancelled)
    assert paths(active) == [str(pooled.denied / "third.yaml")]
    assert active.accessed[str(pooled.notes)] == 3
    assert type(error) is Cancelled and reported(said, pooled.labels) == [first]


@needs_generator
def test_an_interrupted_wait_counts_the_process_it_waited_for_once_it_answers(pooled, monkeypatch):
    first, second, third = pooled.labels
    monkeypatch.setattr(Pool, "late", (first,))
    said = []
    probe = reads_and_is_refused(pooled, {first: "first.yaml", third: "third.yaml"})
    error, active = pooled.run(probe, said.append)
    # The first process answered after the interrupt, and its audit is counted, in label order.
    assert paths(active) == [str(pooled.denied / "first.yaml"), str(pooled.denied / "third.yaml")]
    assert active.accessed[str(pooled.notes)] == 3
    assert type(error) is KeyboardInterrupt and said == []


@needs_generator
def test_an_interrupt_after_a_failure_still_counts_the_processes_that_answered(pooled, monkeypatch):
    first, second, third = pooled.labels
    monkeypatch.setattr(Pool, "pending", (second,))
    turned = reads_and_is_refused(pooled, {third: "third.yaml"})

    def probe(arch, label):
        if label == first:
            raise RuntimeError(BROKE)
        return turned(arch, label)

    error, active = pooled.run(probe)
    # The wait for the second process, which is still probing, is interrupted. The third had
    # answered, and what it read is counted.
    assert paths(active) == [str(pooled.denied / "third.yaml")]
    assert active.accessed[str(pooled.notes)] == 1
    # The interrupt leaves the listing, after the failure it came on top of.
    assert type(error) is KeyboardInterrupt and type(error.__context__) is RuntimeError
    assert str(error.__context__) == BROKE


@needs_generator
def test_clean_probe_processes_are_listed_and_reported_in_label_order(pooled, monkeypatch):
    def probe(arch, label):
        open(pooled.notes).close()
        return [label], {}

    monkeypatch.setattr(mx, "_compute", probe)
    said = []
    with fakes.session(pooled.notes.parent) as active:
        found = mx.matrix(ARCH, only=pooled.labels, workers=2, progress=said.append)
    assert found == {label: ([label], {}) for label in pooled.labels}
    assert list(found) == list(pooled.labels) and active.violations == []
    assert active.accessed[str(pooled.notes)] == 3
    assert reported(said, pooled.labels) == list(pooled.labels)
