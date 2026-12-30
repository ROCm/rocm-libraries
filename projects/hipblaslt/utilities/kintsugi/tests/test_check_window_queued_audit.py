# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A parse the pool took before it failed to start a process is still counted.

The interpreter's process pool queues a call and then starts a process for it. Where that
start fails (the host is out of processes), handing the parse out has failed although the
pool holds it, and a check process the pool already has makes it. The loop that reads
ahead (``coverage.window``) keeps such a parse like any other. What its guard checked by
the pool's end is counted in the session's audit, which stays clean, and the loop goes on
in place. A parse whose audit cannot be counted stays unreported, and the refusal is left.

Real spawned check processes. The start of one more is refused from this process while a
parse is handed out. No generator, scorer or GPU.
"""

import concurrent.futures
import contextlib
import errno
import multiprocessing
import os
import threading
import time
import types

import pytest
from kintsugi.advisor.zeroshot import coverage, guard

from . import job_check_cases as cases

WAIT = 60  # seconds a test waits for check processes before it fails
# Skipped where the build itself starts no check process (``coverage.poolable``).
pooled = pytest.mark.skipif(
    not coverage.poolable(),
    reason="no check process is started here: an older Python, small pipes, a long "
    "interpreter path, or the signal that ends a pool's processes ignored or blocked",
)


@pytest.fixture(autouse=True)
def nothing_left_behind():
    """Every test ends without a live check process and with nothing stated on its thread."""
    yield
    assert multiprocessing.active_children() == []
    assert not coverage.stated()


def _until(condition):
    """Wait, up to ``WAIT`` seconds, until ``condition()`` holds; whether it does."""
    deadline = time.monotonic() + WAIT
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(condition())


def _refused(tmp_path, monkeypatch, at_once=False, prepare=None):
    """A loop over five parses, with three check processes stated under a session guard,
    in which a process the pool starts for a parse it is handed cannot start because the
    host is out of processes. By then the pool has queued that parse. Unless ``at_once``,
    the start is refused only once a process the pool already has is making that parse.
    ``prepare(active, found)`` is called with the session guard before the loop.

    ``found`` holds ``active`` (the guard), ``notes`` (the directory of each parse, where
    its process notes that it began and ended), ``refused`` (``[(the parse that was being
    handed out, whether a process was making it)]``), ``parses`` and ``here`` (the loop's
    parses and this process's own)."""
    notes = [tmp_path / f"notes-{index}" for index in range(5)]
    for directory in notes:
        directory.mkdir()
    # Each parse goes on only once the marker of its own directory is noted.
    contents = [f"wait {directory / 'go'}\n".encode() for directory in notes]
    found = types.SimpleNamespace(notes=notes, refused=[], here=[cases.parse(c) for c in contents])
    handing = []

    def release(directories):
        for directory in directories:
            cases.note(str(directory), "go")

    start = multiprocessing.context.SpawnProcess.start

    def started_or_refused(process):
        if not handing:  # the pool's first process, or one for a wake-up call
            return start(process)
        (at,) = handing
        making = True
        if not at_once:
            release(notes[:at])  # the parses handed out before it end, and it is next
            making = _until(lambda: any(notes[at].glob("started-*")))
        found.refused.append((at, making))
        raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN))

    class Released(concurrent.futures.ProcessPoolExecutor):
        """A pool of check processes whose parses may all go on once it is ended."""

        def shutdown(self, wait=True, *, cancel_futures=False):
            release(notes)
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", started_or_refused)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Released)

    def reading():
        with coverage.window(cases.parse, len(contents)) as ahead:
            for index, data in enumerate(contents):
                ahead.reading(len(data))
                handing.append(index)
                try:
                    ahead.add(data, data)
                finally:
                    handing.clear()
                while ahead.full():
                    yield ahead.next()
            while ahead:
                yield ahead.next()

    # Whatever happens, no parse waits for its marker longer than the test waits.
    bounded = threading.Timer(WAIT, release, [notes])
    bounded.start()
    try:
        with guard.LibraryFree(allowed_roots=[str(tmp_path)]) as found.active:
            if prepare is not None:
                prepare(found.active, found)
            with coverage.beside(), coverage.checking(3), contextlib.closing(reading()) as turns:
                found.parses = [made[0] if made else cases.parse(data) for data, made in turns]
    finally:
        bounded.cancel()
        bounded.join(WAIT)
    return found


def _made(found):
    """``(pid, the note that it began, the note that it ended)`` of the check process that
    made the parse whose handing out failed; None if no process made it."""
    at = found.refused[0][0]
    began = list(found.notes[at].glob("started-*"))
    if not began:
        return None
    (note,) = began
    pid = int(note.name.removeprefix("started-"))
    return pid, str(note), str(found.notes[at] / f"ended-{pid}")


def _in_place(found):
    """The loop went on in place. Every item is judged with its parse, made here; the
    processes of the pool that failed are in the session's audit, and none is complete."""
    assert found.parses == found.here
    assert {value["pid"] for value in found.parses} == {os.getpid()}
    children = found.active.children.values()
    assert children and not any(child["complete"] for child in children)


@pooled
def test_a_parse_queued_before_a_process_could_not_start_is_counted(tmp_path, monkeypatch):
    found = _refused(tmp_path, monkeypatch)
    active = found.active
    # One start was refused, while a parse was handed out, and a check process the pool
    # already had was making that parse by then.
    assert len(found.refused) == 1 and found.refused[0][1] is True
    pid, began, ended = _made(found)
    assert pid != os.getpid() and pid in active.children
    # What the guard of that parse checked is in the session's audit. That is the two notes
    # its process wrote, when it began and when it ended.
    assert began in active.accessed and ended in active.accessed
    # Every parse that was handed out has reported, so no refusal is left and the audit is clean.
    assert not active.violations and active.report()["clean"] is True
    _in_place(found)


@pooled
def test_a_start_refused_at_once_leaves_no_parse_unreported(tmp_path, monkeypatch):
    found = _refused(tmp_path, monkeypatch, at_once=True)
    active = found.active
    assert len(found.refused) == 1
    # The pool held the parse it could not start a process for. Either it never reached a
    # process, or one the pool already had made it by the pool's end, and then what its guard
    # checked is counted. No refusal either way, and the audit is clean.
    made = _made(found)
    if made is not None:
        assert made[0] in active.children and {made[1], made[2]} <= set(active.accessed)
    assert not active.violations and active.report()["clean"] is True
    _in_place(found)


@pooled
def test_a_parse_whose_audit_cannot_be_counted_stays_unreported(tmp_path, monkeypatch):
    spoiled = []

    def prepare(active, found):
        absorb = active.absorb

        def out_of_memory(pid, events, paths, violations, complete=None):
            """The session's guard cannot count the audit of the parse whose handing out
            failed, which is the first one that holds a path of that parse's directory."""
            mine = str(found.notes[found.refused[0][0]]) if found.refused else None
            if mine and not spoiled and any(path.startswith(mine) for path in paths):
                spoiled.append(pid)
                raise MemoryError("no room to count this audit")
            return absorb(pid, events, paths, violations, complete=complete)

        monkeypatch.setattr(active, "absorb", out_of_memory)

    found = _refused(tmp_path, monkeypatch, prepare=prepare)
    active = found.active
    assert len(found.refused) == 1 and found.refused[0][1] is True
    # The parse was made and reported, but its audit could not be counted.
    pid, began, ended = _made(found)
    assert spoiled == [pid] and began not in active.accessed and ended not in active.accessed
    # So it is not taken as reported. Every check process of the loop keeps the refusal,
    # and the audit is not clean.
    refusals = [{**coverage.UNREPORTED, "pid": child} for child in sorted(active.children)]
    assert sorted(active.violations, key=lambda refusal: refusal["pid"]) == refusals
    assert active.report()["clean"] is False
    _in_place(found)
