# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A check process loads the modules its parser is told by before the guard of a parse is on.

A check process of a loop that reads ahead (``coverage.window``) tells its parser at every
parse. The parser is the interpreter's text encoding (``locale``) and PyYAML's loaders.
Loading a module opens its files, and a spawned process has not loaded PyYAML when it starts.
Its first call (``coverage._begin``) loads what telling the parser takes, where no guard is on
yet, so the answer of a parse reports what the parse opened and no more. The bytecode of the
parser's modules is not in it.

The processes are real spawned ones. One is a check process as the window starts one, whose
first call is a parse, and the others are the check processes of a loop. No generator, scorer
or GPU.
"""

import concurrent.futures
import contextlib
import importlib.util
import locale
import multiprocessing
import os
import pickle
import sys
import threading
import time

import pytest
import yaml
from kintsugi.advisor.zeroshot import coverage, guard, mx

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


def _parser_files():
    """What a process opens to load the modules its parser is told by, which is the source and
    the bytecode of ``locale`` and of every module of PyYAML, and PyYAML's directory."""
    loaded = [module for name, module in list(sys.modules.items()) if name.split(".")[0] == "yaml"]
    found = set(yaml.__path__)
    for module in (locale, *loaded):
        source = getattr(module, "__file__", None) or ""
        if source.endswith(".py"):
            found.update((source, importlib.util.cache_from_source(source)))
    return found


def _until(condition):
    """Wait, up to ``WAIT`` seconds, until ``condition()`` holds; whether it does."""
    deadline = time.monotonic() + WAIT
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(condition())


@pooled
def test_the_first_answer_of_a_new_check_process_holds_no_file_of_its_parser():
    data = b"Solutions:\n- {MXScaleFormat: [1, 2]}\n- {}\n"
    # A process as the window starts its check processes (``_Window.start``). Its first
    # call is a parse, so it was not asked for its parser before, as the first of a pool is.
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=coverage._begin,
    )
    with pool:
        answer, audit = pool.submit(coverage._answer, None, mx.solution_formats, data, 500).result(
            WAIT
        )
    assert audit["pid"] != os.getpid() and not audit["violations"]
    # The gate's parse of these bytes, made under this process's parser.
    fingerprint, pickled = answer
    assert fingerprint == coverage._fingerprint()
    assert pickle.loads(pickled) == mx.solution_formats(data) == [[1, 2], None]
    # The guard of that parse checked no file of ``locale`` or of PyYAML.
    assert _parser_files() and not sorted(_parser_files() & set(audit["paths"])), audit["paths"]


@contextlib.contextmanager
def _session(work_dir):
    """An active session guard over ``work_dir``, as a build of the command line has one."""
    with guard.LibraryFree(allowed_roots=[str(work_dir)]) as active:
        yield active


@pooled
def test_no_check_process_of_a_loop_reports_a_file_of_its_parser(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    # Two parses that each go on only once the marker is noted. Each is made by a process
    # of its own, and at most one of the two was asked for its parser before its parse.
    contents = [f"wait {notes / 'go'}\n{index}".encode() for index in (0, 1)]
    both = []

    def release():
        try:
            both.append(_until(lambda: len(list(notes.glob("started-*"))) == 2))
        finally:
            cases.note(str(notes), "go")

    def reading():
        with coverage.window(cases.parse, len(contents)) as ahead:
            for data in contents:
                ahead.reading(len(data))
                ahead.add(data, data)
                while ahead.full():
                    yield ahead.next()
            while ahead:
                yield ahead.next()

    thread = threading.Thread(target=release, daemon=True)
    with _session(tmp_path) as active, coverage.beside(), coverage.checking(2):
        thread.start()
        with contextlib.closing(reading()) as turns:
            found = [made[0] if made else cases.parse(data) for data, made in turns]
    thread.join(WAIT)
    assert not thread.is_alive() and both == [True]
    # Each parse was made by a check process of its own, which reported all it checked.
    pids = {value["pid"] for value in found}
    assert len(pids) == 2 and os.getpid() not in pids and pids == set(active.children)
    assert all(child["complete"] for child in active.children.values())
    assert not active.violations
    # What each parse opened under its guard, the notes that it began and ended, is in the
    # session's audit.
    for pid in pids:
        assert {str(notes / f"started-{pid}"), str(notes / f"ended-{pid}")} <= set(active.accessed)
    # Neither reported a file of ``locale`` or of PyYAML, so none is in the session's audit.
    assert not sorted(_parser_files() & set(active.accessed))
