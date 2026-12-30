# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""An interrupt of a check process does not lose what the guard of its parse checked.

A check process of a loop that reads ahead (``coverage.window``) answers each parse with
what its guard checked meanwhile. An interrupt (SIGINT) that reaches it while that guard is
on ends the parse, not the report. The loop parses in place, and the session's audit counts
what the process opened and what its guard refused. An interrupt that ends the call without
its report (here, while the report is built) leaves the refusal ``coverage.UNREPORTED`` for
every check process of the loop when the loop ends, and none of them is complete.

Real spawned check processes, which import this module by name. ``interrupted`` fixes the
moment of the interrupt from inside the check process. No generator, scorer or GPU.
"""

import contextlib
import multiprocessing
import os
import signal

import pytest
from kintsugi.advisor.zeroshot import coverage, guard

from . import job_check_cases as cases

DENIED = "TensileLibrary.yaml"  # a name every guard refuses, that of a built kernel library file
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


def _interrupt():
    """Interrupt this process as Ctrl-C does, with the signal taken by the interpreter's own
    handler. The handler is put in place here because a test run may have been started with
    the signal ignored."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.raise_signal(signal.SIGINT)


def _interrupt_at(module, name):
    """The next call of ``module.name`` in this process interrupts the process, once."""
    real = getattr(module, name)

    def interrupting(*given, **named):
        setattr(module, name, real)
        _interrupt()
        return real(*given, **named)

    setattr(module, name, interrupting)


def interrupted(data):
    """``cases.parse`` of bytes ``<when> <directory>``. In a check process it first notes
    itself in the directory, which the guard of the parse checks, and the process is
    interrupted at ``when``, which is ``parse`` (during the parse), ``parser`` (when the
    process tells its parser again, after the parse has returned) or ``report`` (when it
    builds the report of what its guard checked). At ``refused`` it is interrupted during
    the parse, once the guard has refused it a file of the directory. Other bytes, and this
    process, are not interrupted."""
    when, _, directory = bytes(data).partition(b" ")
    moments = (b"parse", b"refused", b"parser", b"report")
    if multiprocessing.parent_process() is None or when not in moments:
        return cases.parse(data)
    if when == b"refused":
        with contextlib.suppress(PermissionError):  # the guard of this parse refuses it
            open(os.path.join(directory.decode(), DENIED)).close()
        _interrupt()
    cases.note(directory.decode(), f"opened-{os.getpid()}")
    if when == b"parse":
        _interrupt()
    value = cases.parse(data)
    if when == b"parser":
        _interrupt_at(coverage, "_fingerprint")
    elif when == b"report":
        _interrupt_at(os, "getpid")
    return value


@contextlib.contextmanager
def _session(work_dir):
    """An active session guard over ``work_dir``, as a build of the command line has one."""
    with guard.LibraryFree(allowed_roots=[str(work_dir)]) as active:
        yield active


@contextlib.contextmanager
def _stating(workers):
    """Check processes stated as a build of the driver's command line states them."""
    with coverage.beside(), coverage.checking(workers):
        yield


def _loop(contents, parse, sent=bytes):
    """``[parse(data) for data in contents]`` by a loop written as the gate's and the
    freeze's are. Its reading half tells a window what it read (``sent(data)`` is what a
    check process is handed), and its body takes the parse a check process made or parses in
    place."""

    def reading():
        with coverage.window(parse, len(contents)) as ahead:
            for data in contents:
                ahead.reading(len(data))
                ahead.add(data, sent(data))
                while ahead.full():
                    yield ahead.next()
            while ahead:
                yield ahead.next()

    with contextlib.closing(reading()) as turns:
        return [made[0] if made else parse(data) for data, made in turns]


def _anywhere(values):
    """Parses without the process that made them."""
    return [{**value, "pid": 0} for value in values]


def _noted(notes):
    """The check process that noted itself in ``notes``, and the path of its note."""
    (note,) = notes.iterdir()
    return int(note.name.removeprefix("opened-")), str(note)


@pooled
@pytest.mark.parametrize("when", ["parse", "parser"])
def test_an_interrupted_parse_still_reports_what_its_guard_checked(tmp_path, when):
    notes = tmp_path / "notes"
    notes.mkdir()
    contents = [b"zero", f"{when} {notes}".encode(), b"two", b"three"]
    with _session(tmp_path) as active, _stating(2):
        found = _loop(contents, interrupted)
    # Every item is judged with its parse; the interrupted one was parsed by this process.
    assert _anywhere(found) == _anywhere(cases.parse(data) for data in contents)
    assert found[1]["pid"] == os.getpid()
    # What the interrupted process opened under its guard is in the session's audit.
    pid, note = _noted(notes)
    assert pid != os.getpid() and note in active.accessed
    assert active.children[pid]["distinct_paths"] >= 1
    # It reported all it checked and ended in order, so it is complete and the audit is clean.
    assert all(child["complete"] for child in active.children.values())
    assert not active.violations and active.report()["clean"] is True


@pooled
def test_an_interrupted_parse_still_reports_what_its_guard_refused(tmp_path):
    contents = [b"zero", f"refused {tmp_path}".encode(), b"two", b"three"]
    with _session(tmp_path) as active, _stating(2):
        found = _loop(contents, interrupted)
    assert _anywhere(found) == _anywhere(cases.parse(data) for data in contents)
    assert found[1]["pid"] == os.getpid()
    # The refusal of the interrupted process's guard is in the session's audit, with the
    # path and the process, and the audit is not clean.
    assert len(active.violations) == 1 and active.report()["clean"] is False
    refusal = active.violations[0]
    assert refusal["event"] == "open" and refusal["path"] == str(tmp_path / DENIED)
    assert refusal["pid"] != os.getpid() and active.children[refusal["pid"]]["violations"] == 1


@pooled
def test_a_parse_that_ends_without_its_report_leaves_the_refusal(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    contents = [b"zero", f"report {notes}".encode(), b"two", b"three", b"four", b"five"]
    with _session(tmp_path) as active, _stating(2):
        found = _loop(contents, interrupted)
    # A check process opened a file under its guard, and its report did not come back.
    pid, note = _noted(notes)
    assert pid in active.children and note not in active.accessed
    # So, when the loop has ended, no check process of it is complete, each holds the
    # refusal that says so, and the audit is not clean.
    children = active.children.values()
    assert not any(child["complete"] for child in children)
    assert [child["violations"] for child in children] == [1] * len(children)
    refusals = [{**coverage.UNREPORTED, "pid": child} for child in sorted(active.children)]
    assert sorted(active.violations, key=lambda refusal: refusal["pid"]) == refusals
    assert active.report()["clean"] is False
    # Every item is judged with its parse; the one whose report did not come back was
    # parsed by this process.
    assert _anywhere(found) == _anywhere(cases.parse(data) for data in contents)
    assert found[1]["pid"] == os.getpid()


@pooled
@pytest.mark.parametrize("unsendable", ["parse", "data"])
def test_what_cannot_be_sent_to_a_check_process_is_parsed_in_place(tmp_path, unsendable):
    contents = [b"zero", b"one", b"two"]
    # A parse function, or data, that pickle cannot write never reaches a check process. The
    # pool fails to send it, in this process.
    parse = (lambda data: cases.parse(data)) if unsendable == "parse" else cases.parse
    sent = memoryview if unsendable == "data" else bytes
    with _session(tmp_path) as active, _stating(2):
        found = _loop(contents, parse, sent)
    assert found == [cases.parse(data) for data in contents]
    # The check processes were started, checked nothing and ended in order, so no report is
    # missing, and none is taken to be.
    assert active.children and all(child["complete"] for child in active.children.values())
    assert not active.violations and active.report()["clean"] is True
