# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The journals of a pool of probe processes. The journal directory goes when the pool
cannot be made. When the pool's own close fails, the journals are read into the session's
audit, each refusal once, and removed if the processes that write them have ended; if one may
still write, they are kept and the audit says so. Real probe processes for the ways out.
CPU only."""

import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import discovery, guard

from . import probe_pool_journal_cases as cases
from .test_discovery import gone, until


def library(tmp_path, name="library"):
    """A kernel library file under ``tmp_path``/denied, the root the tests' guard denies."""
    path = tmp_path / "denied" / "Tensile" / "Logic" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Solutions: []\n")
    return path


def executor(calls, interrupted):
    """A probe pool's executor that notes each shutdown in ``calls`` as ``(wait,
    cancel_futures)`` and is interrupted as ``interrupted(cancel_futures)`` says. That is
    "before" it has done anything, "after" it has done its work (its processes are gone), or
    not at all."""

    class Noted(ProcessPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            calls.append((wait, cancel_futures))
            when = interrupted(cancel_futures)
            if when == "before":
                raise KeyboardInterrupt
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            if when == "after":
                raise KeyboardInterrupt

    return Noted


def test_a_probe_pool_that_cannot_be_made_leaves_no_journal_directory(tmp_path, monkeypatch):
    made = []

    def directory(**options):
        made.append(tmp_path / f"journals-{len(made)}")
        made[-1].mkdir()
        return str(made[-1])

    def refuse(**_options):
        raise OSError("no more processes")

    monkeypatch.setattr(discovery.tempfile, "mkdtemp", directory)
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", refuse)
    with pytest.raises(OSError, match="no more processes"):
        discovery.Probes(2)
    assert len(made) == 1 and not made[0].exists()


def test_a_pool_that_cannot_be_made_removes_its_directory_without_reading_it(tmp_path, monkeypatch):
    def refuse(**_options):
        raise OSError("no more processes")

    # The temporary root lies under a root the session's guard denies. To read the new
    # directory there would be a refused read of this process, and would leave it behind.
    root = tmp_path / "denied" / "tmp"
    root.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", refuse)
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        with pytest.raises(OSError, match="no more processes"):
            discovery.Probes(2)
    assert active.violations == [] and os.listdir(root) == []


@pytest.mark.parametrize("left", ["normally", "on an error"])
def test_the_journals_are_closed_though_the_pools_own_close_fails(tmp_path, monkeypatch, left):
    calls, reached, stopped = [], [], left == "on an error"
    denied = library(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # The close this way out makes is interrupted as it ends, when the processes are gone.
    interrupted = lambda cancel: "after" if cancel is stopped else None  # noqa: E731
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", executor(calls, interrupted))
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        with pytest.raises(KeyboardInterrupt), discovery.Probes(1) as pool:
            answer = pool.submit(cases.reads, str(denied))
            until(answer.done)  # the probe has answered, and nobody reads the answer
            reached.append("answered")
            if stopped:
                raise Cancelled("the server stopped this job")
    # The block got that far, and the pool was left the way this case is about.
    assert reached == ["answered"] and calls == [(True, stopped)]
    pid = answer.result()[0]
    # The probe process was refused the read and journalled it. Its answer was never read,
    # and the pool's close, or its stop, failed. The journal is read all the same, so the
    # refusal is in the session's audit, and the process's report counts as incomplete.
    assert [(r["path"], r["pid"]) for r in active.violations] == [(str(denied), pid)]
    assert active.children[pid]["violations"] == 1 and active.children[pid]["complete"] is False
    assert active.report()["clean"] is False
    assert not os.path.exists(pool.journals)
    assert gone({pid}) and multiprocessing.active_children() == []


def test_a_refusal_is_counted_once_whatever_order_the_answers_are_read_in(tmp_path, monkeypatch):
    calls, reached = [], []
    first, second = library(tmp_path, "first"), library(tmp_path, "second")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    interrupted = lambda cancel: "after" if cancel else None  # noqa: E731
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", executor(calls, interrupted))
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        with pytest.raises(KeyboardInterrupt), discovery.Probes(1) as pool:
            answers = [pool.submit(cases.reads, str(path)) for path in (first, second)]
            until(lambda: all(answer.done() for answer in answers))
            reached.append("answered")
            try:
                pool.result(answers[1])  # the later answer first, which raises for its refusal
            finally:
                reached.append("read")
    assert reached == ["answered", "read"] and calls == [(True, True)]
    # One process journalled both refusals, in order. The second reached the audit with
    # its answer; then the stop failed. The first comes from the journal, and the second is
    # not counted again.
    assert sorted(r["path"] for r in active.violations) == sorted([str(first), str(second)])
    assert not os.path.exists(pool.journals)
    assert multiprocessing.active_children() == []


def test_a_refusal_whose_counting_failed_is_read_from_the_journal(tmp_path, monkeypatch):
    calls, reached = [], []
    denied = library(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", executor(calls, lambda cancel: None))
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        absorb, failures = active.absorb, [KeyboardInterrupt()]

        def once(*arguments, **options):  # interrupted as the audit takes its first report
            if failures:
                raise failures.pop()
            return absorb(*arguments, **options)

        monkeypatch.setattr(active, "absorb", once)
        with pytest.raises(KeyboardInterrupt), discovery.Probes(1) as pool:
            answer = pool.submit(cases.reads, str(denied))
            until(answer.done)
            reached.append("answered")
            raise Cancelled("the server stopped this job")
    # The stop went through; the failure was the one in the counting that follows it.
    assert reached == ["answered"] and calls == [(True, True)] and not failures
    pid = answer.result()[0]
    # The refusal was not in the audit when the counting failed, so it is not booked as
    # counted, and the journal brings it in.
    assert [(r["path"], r["pid"]) for r in active.violations] == [(str(denied), pid)]
    assert active.report()["clean"] is False
    assert not os.path.exists(pool.journals)
    assert gone({pid}) and multiprocessing.active_children() == []


@pytest.mark.parametrize("left", ["normally", "on an error"])
def test_a_journal_whose_writer_may_still_write_is_kept(tmp_path, monkeypatch, left):
    calls, reached, pools = [], [], []
    denied, started, go = library(tmp_path), tmp_path / "started", tmp_path / "go"
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", executor(calls, lambda cancel: "before"))

    def interrupt(group, signal_):
        raise KeyboardInterrupt

    def journalled(journal):
        with open(journal, encoding="utf-8") as lines:
            return [json.loads(line) for line in lines.read().splitlines()[1:]]

    try:
        with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
            # Left normally, the pool's close is interrupted before it has done anything.
            # Left on an error, its stop is, before it has ended a process.
            with monkeypatch.context() as patch:
                if left == "on an error":
                    patch.setattr(os, "killpg", interrupt)
                with pytest.raises(KeyboardInterrupt), discovery.Probes(1) as pool:
                    pools.append(pool)
                    pool.submit(cases.reads, str(denied), str(started), str(go))
                    until(started.exists)  # the process is in its probe and has read nothing
                    reached.append("running")
                    if left == "on an error":
                        raise Cancelled("the server stopped this job")
            pid = int(started.read_text())
            assert reached == ["running"]
            assert calls == ([(True, False)] if left == "normally" else [])
            # The process lives and may still be refused a read, so its journal is neither
            # read nor removed, and the audit says that the journals are kept, and where.
            (kept,) = active.violations
            assert (kept["event"], kept["path"]) == ("journal", pool.journals)
            assert "kept" in kept["reason"] and active.report()["clean"] is False
            assert active.children[pid]["complete"] is False
            journal = os.path.join(pool.journals, f"{pid}.jsonl")
            assert not gone({pid}) and journalled(journal) == []
            go.touch()  # the probe goes on and is refused its read, which the journal records
            until(lambda: len(journalled(journal)) == 1)
            assert journalled(journal)[0]["path"] == str(denied)
    finally:
        go.touch()
        for pool in pools:  # the executor's own close ends the process
            ProcessPoolExecutor.shutdown(pool.pool, wait=True)
    assert multiprocessing.active_children() == []


def test_an_entry_that_is_no_journal_does_not_end_the_reading_of_the_journals(
    tmp_path, monkeypatch
):
    calls, reached = [], []
    denied = library(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", executor(calls, lambda cancel: "after"))
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        with pytest.raises(KeyboardInterrupt), discovery.Probes(1) as pool:
            answer = pool.submit(cases.reads, str(denied))
            until(answer.done)
            odd = os.path.join(pool.journals, "0-notes.txt")  # read before any journal
            with open(odd, "w") as notes:
                notes.write("not a journal\n")
            reached.append("answered")
    assert reached == ["answered"] and calls == [(True, False)]
    pid = answer.result()[0]
    # The interrupt is still the error. The odd entry is a failure of the audit by itself,
    # and the journal after it is read.
    assert [(r["path"], r["pid"]) for r in active.violations] == [(odd, 0), (str(denied), pid)]
    assert not os.path.exists(pool.journals)
    assert gone({pid}) and multiprocessing.active_children() == []
