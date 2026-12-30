# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A coverage-cache entry that is not a regular file is a miss that no reader waits for.

The open of a pipe waits for its writer. The readers of the cache are ``coverage._cache_load``
(the matrix and the form rows) and ``mx._load`` (the MX cases); the probes are the stand-ins
of ``test_coverage_cache`` and ``test_mx_command``. CPU only.
"""

import errno
import os
import stat
import threading
import time

import pytest
from kintsugi.advisor.zeroshot import coverage, mx, stages

from .advisor_cases import needs_generator
from .test_coverage_cache import ARCH, fake, files  # noqa: F401 - fake is the fixture
from .test_mx_command import F8, PRE, probes, verdict  # noqa: F401 - probes is the fixture

pytestmark = pytest.mark.skipif(
    not (hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK")),
    reason="needs named pipes, and an open that does not wait to release a reader that does",
)

PATIENCE = 20.0  # seconds a reader has before it counts as waiting for the pipe's writer
NO_WAIT = getattr(os, "O_NONBLOCK", 0)  # saved here; one test removes the flag from os


@pytest.fixture(autouse=True)
def nothing_left(monkeypatch):
    """What an enumeration keeps in the process beside its memo is this test's alone."""
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    monkeypatch.setattr(stages, "_PRODUCED", {})


def unaided(read, pipe):
    """``(whether read() returned by itself, what it returned)``. A reader that still runs
    after PATIENCE is released by opening the other end of ``pipe``. It then reads an empty
    entry, so the test ends either way."""
    box = {}

    def body():
        try:
            box["value"] = read()
        except BaseException as error:  # noqa: BLE001 - raised again in the test's thread
            box["error"] = error

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(PATIENCE)
    alone = not thread.is_alive()
    deadline = time.monotonic() + PATIENCE
    while thread.is_alive() and time.monotonic() < deadline:
        try:
            if stat.S_ISFIFO(os.lstat(pipe).st_mode):
                os.close(os.open(pipe, os.O_WRONLY | NO_WAIT))
        except OSError:
            pass  # no reader has opened the pipe yet
        thread.join(0.05)
    assert not thread.is_alive(), "the reader could not be released"
    if "error" in box:
        raise box["error"]
    return alone, box["value"]


@pytest.mark.parametrize("kind", ["matrix", "variants"])
def test_a_pipe_in_place_of_an_entry_is_a_miss_and_is_replaced(
    fake, monkeypatch, kind  # noqa: F811 - the fixture
):
    calls, _, cache = fake
    rows_of = {"matrix": coverage.matrix, "variants": coverage.variant_rows}[kind]
    counted = {"matrix": "probe", "variants": "variants"}[kind]

    def later():  # the memos of a later process
        monkeypatch.setattr(coverage, "_MATRIX", {})
        monkeypatch.setattr(coverage, "_VARIANTS", {})

    first = rows_of(ARCH)
    (path,) = files(cache, kind)
    once = calls[counted]
    path.unlink()
    os.mkfifo(path)
    later()
    alone, rows = unaided(lambda: rows_of(ARCH), path)
    assert alone, f"the reader of the {kind} entry waited for a writer of the pipe"
    assert rows == first and calls[counted] == 2 * once
    # A process that writes the cache stores what it probed over the pipe, so the next one hits.
    assert stat.S_ISREG(path.lstat().st_mode)
    later()
    assert rows_of(ARCH) == first and calls[counted] == 2 * once


@needs_generator
def test_a_pipe_in_place_of_an_mx_record_is_a_miss_and_is_replaced(
    probes, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    probes.answers[served] = verdict(served)
    coverage.set_cache_dir(tmp_path)
    first = mx.matrix(ARCH, only=[F8])
    (path,) = tmp_path.iterdir()
    record = path.read_text()
    path.unlink()
    os.mkfifo(path)
    monkeypatch.setattr(mx, "_MATRIX", {})
    alone, found = unaided(lambda: mx.matrix(ARCH, only=[F8]), path)
    assert alone, "the reader of the MX record waited for a writer of the pipe"
    assert found == first and probes.probed == [served, served]
    assert stat.S_ISREG(path.lstat().st_mode) and path.read_text() == record


# --- the read both readers share -------------------------------------------------------------


def opens(monkeypatch, refuse=lambda flags: False):
    """The ``(path, flags)`` of every later ``os.open``, in a list that fills as they are
    made. An open whose flags ``refuse`` accepts fails as one that would have to wait."""
    made, real = [], os.open

    def record(path, flags, *rest, **options):
        made.append((path, flags))
        if refuse(flags):
            raise BlockingIOError(errno.EWOULDBLOCK, "the open would have to wait")
        return real(path, flags, *rest, **options)

    monkeypatch.setattr(os, "open", record)
    return made


def test_an_entry_is_read_as_text_from_a_regular_file_with_one_open(tmp_path, monkeypatch):
    entry, link = tmp_path / "entry.json", tmp_path / "link.json"
    entry.write_text('{"rows": []}\n')
    link.symlink_to(entry)
    made = opens(monkeypatch)
    assert coverage._entry_text(entry) == coverage._entry_text(link) == '{"rows": []}\n'
    assert [path for path, _ in made] == [entry, link]
    # An entry that is not there is still asked for by one open, which is what says so.
    absent, below = tmp_path / "absent.json", entry / "below.json"
    with pytest.raises(FileNotFoundError):
        coverage._entry_text(absent)
    with pytest.raises(NotADirectoryError):
        coverage._entry_text(below)
    assert [path for path, _ in made] == [entry, link, absent, below]


@pytest.mark.parametrize("what", ["pipe", "directory", "device"])
def test_what_is_not_a_regular_file_is_not_opened(tmp_path, monkeypatch, what):
    path = tmp_path / "entry.json"
    if what == "pipe":
        os.mkfifo(path)
    elif what == "directory":
        path.mkdir()
    else:
        path.symlink_to(os.devnull)  # a link to a device, whose driver decides what an open does
    made = opens(monkeypatch)
    alone, text = unaided(lambda: coverage._entry_text(path), path)
    assert alone and text is None and made == []


def test_a_pipe_put_there_after_the_path_was_examined_is_not_waited_for(tmp_path, monkeypatch):
    entry, pipe = tmp_path / "entry.json", tmp_path / "pipe.json"
    entry.write_text("{}\n")
    os.mkfifo(pipe)
    examined = os.stat(entry)  # a regular file, which the path was a moment before
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", lambda path, **options: examined)
        alone, text = unaided(lambda: coverage._entry_text(pipe), pipe)
    assert alone and text is None


def test_an_open_that_would_have_to_wait_for_a_regular_file_waits_for_it(tmp_path, monkeypatch):
    """A lease on the entry, or data that has to be recalled, refuses the open that does not
    wait. The entry is then opened as a plain read opens it, and is a hit all the same."""
    entry = tmp_path / "entry.json"
    entry.write_text('{"rows": []}\n')
    made = opens(monkeypatch, refuse=lambda flags: flags & NO_WAIT)
    assert coverage._entry_text(entry) == '{"rows": []}\n'
    assert [bool(flags & NO_WAIT) for _, flags in made] == [True, False]


def test_a_path_that_cannot_be_examined_is_a_miss_and_is_not_opened(tmp_path, monkeypatch):
    """What is at the path is then unknown, and it could be something whose open waits."""
    entry = tmp_path / "entry.json"
    entry.write_text('{"rows": []}\n')

    def unreadable(path, **options):
        raise OSError(errno.EIO, "the path cannot be examined")

    made = opens(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", unreadable)
        with pytest.raises(OSError) as refused:
            coverage._entry_text(entry)
        assert refused.value.errno == errno.EIO and made == []
        assert coverage._cache_load(entry, "matrix", {}) is None and made == []


def test_without_an_open_that_does_not_wait_a_regular_file_is_read_as_before(tmp_path, monkeypatch):
    """A platform without the flag has no ``os.set_blocking`` for a file either. The entry is
    read with a plain read, and what is not a regular file is still not opened."""
    entry, pipe = tmp_path / "entry.json", tmp_path / "pipe.json"
    entry.write_text('{"rows": []}\n')
    os.mkfifo(pipe)
    monkeypatch.delattr(os, "O_NONBLOCK")
    monkeypatch.delattr(os, "set_blocking")
    made = opens(monkeypatch)
    assert coverage._entry_text(entry) == '{"rows": []}\n' and made == []  # a plain read
    alone, text = unaided(lambda: coverage._entry_text(pipe), pipe)
    assert alone and text is None
    with pytest.raises(FileNotFoundError):
        coverage._entry_text(tmp_path / "absent.json")
