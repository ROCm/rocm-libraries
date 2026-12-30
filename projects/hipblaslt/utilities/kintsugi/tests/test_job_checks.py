# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A job's gate and freeze read every logic file themselves, once and in their order, and
judge every row in its turn. In a build of the driver's command line they read a few rows
ahead of the one they judge and take from a check process the parse of exactly what they
read; anywhere else, and whenever a process cannot give that parse, they are the plain loops.

Real spawned check processes (``job_check_cases``) on jobs of the stub harness
(``parallel_harness``) and of the fake workers. Where the order of events matters the test
fixes it from this process, with a marker file a parse waits for. No generator, scorer or
GPU.
"""

import collections
import concurrent.futures
import contextlib
import datetime
import functools
import hashlib
import io
import json
import multiprocessing
import os
import re
import signal
import stat
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest
import yaml
from kintsugi.advisor.zeroshot import attest
from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import coverage, driver, freeze, mx, provenance

from . import job_check_cases as cases
from . import parallel_harness as harness
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator

ARCH = harness.ARCH
FILES = (freeze.LIST, freeze.RECORD, freeze.MARK)
LABELS = ("a", harness.REFUSE_ALL, "b")  # 12 libraries; every "refused" one fails
LAYOUTS = ("NN", "NT", "TN", "TT")
MX_LABEL = "f8->bf16/f32"
MX_MODE = "BLOCK"  # a block scale mode, to the stubbed catalog below
WAIT = 60  # seconds a test waits for a thread before it fails
# The tests that need check processes are skipped where the build itself starts none
# (``coverage.poolable``). The loops are the plain ones there, and the tests of that run
# everywhere.
pooled = pytest.mark.skipif(
    not coverage.poolable(),
    reason="no check process is started here: an older Python, small pipes, a long "
    "interpreter path, or the signal that ends a pool's processes ignored or blocked",
)


@pytest.fixture(autouse=True)
def one_time(monkeypatch):
    """A freeze records when it was made, so every freeze of a test is made at one time."""
    when = datetime.datetime(2026, 12, 25, 12, tzinfo=datetime.timezone.utc)

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return when

    clock = types.SimpleNamespace(datetime=Clock, timezone=datetime.timezone)
    monkeypatch.setattr(freeze, "datetime", clock)


@pytest.fixture(autouse=True)
def nothing_left_behind(tmp_path, monkeypatch):
    """Every test ends without a live check process and without a journal directory of one,
    and with nothing stated on its thread."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    yield
    assert multiprocessing.active_children() == []
    assert list(scratch.glob("kintsugi-probes-*")) == []
    # No parse gave up waiting for its marker, so no order of events went unobserved.
    assert list(tmp_path.rglob(f"*{cases.MISSED}")) == []
    assert not coverage.stated()
    assert not getattr(coverage._STATED, "beside", False)
    assert not getattr(coverage._STATED, "running", False)


@pytest.fixture
def machine(monkeypatch):
    fakes.machine(monkeypatch)


@pytest.fixture
def grants(monkeypatch):
    """Every claim of a budget's slots, as ``[wanted, granted, held meanwhile, held after]``."""
    found, slots = [], budget_module.Budget.slots

    @contextlib.contextmanager
    def watched(self, wanted=None, *more):
        claim = [wanted]
        found.append(claim)
        try:
            with slots(self, wanted, *more) as count:
                claim += [count, self._used]
                yield count
        finally:
            claim.append(self._used)

    monkeypatch.setattr(budget_module.Budget, "slots", watched)
    return found


@pytest.fixture
def made(monkeypatch):
    """For each item judged by a loop that had check processes stated, whether a check process
    made its parse. In the items' order."""
    found, real = [], coverage._Window.made

    def watched(self, future):
        answer = real(self, future)
        found.append(bool(answer))
        return answer

    monkeypatch.setattr(coverage._Window, "made", watched)
    return found


@pytest.fixture
def pools(monkeypatch):
    """The number of processes of every pool of check processes that is made."""
    found, real = [], concurrent.futures.ProcessPoolExecutor

    class Counted(real):
        def __init__(self, max_workers=None, **options):
            found.append(max_workers)
            super().__init__(max_workers=max_workers, **options)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Counted)
    return found


@contextlib.contextmanager
def _stating(workers, cancelled=None):
    """Check processes stated as a build of the driver's command line states them. With None
    nothing is stated."""
    if workers is None:
        yield
        return
    with coverage.beside(), coverage.checking(workers, cancelled):
        yield


def _files(tmp_path, contents, name="file"):
    """Files that hold ``contents`` (bytes), in a directory of their own."""
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    files = [directory / f"{index}.yaml" for index in range(len(contents))]
    for path, data in zip(files, contents):
        path.write_bytes(data)
    return files


def _reading(files, parse, events):
    """The reading half of a loop over files, written as the gate's and the freeze's are. It
    is a generator that reads each file itself and tells a window what it read."""
    with coverage.window(parse, len(files)) as ahead:
        for path in files:
            try:
                if events is not None:
                    events.append(("read", Path(path).name))
                data = Path(path).read_bytes()
            except Exception as error:  # noqa: BLE001 - raised at this file's turn
                ahead.hold(error)
                break
            ahead.reading(len(data))
            ahead.add((path, data), data)
            while ahead.full():
                yield ahead.next()
        while ahead:
            yield ahead.next()


def _loop(files, parse=cases.parse, events=None, body=None):
    """``[parse(bytes) for each file]`` by a loop written as the gate's and the freeze's are.
    Its reading half reads a file, and its body judges it with the parse of what was read.
    ``events`` receives every read and every judgement, as they happen. ``body(path)`` is more
    of the judging half."""
    parsed = []
    with contextlib.closing(_reading(files, parse, events)) as turns:
        for (path, data), parse_made in turns:
            if events is not None:
                events.append(("judged", Path(path).name))
            if body is not None:
                body(path)
            parsed.append(parse_made[0] if parse_made else parse(data))
    return parsed


def _plain_order(files):
    return [(step, path.name) for path in files for step in ("read", "judged")]


def _anywhere(values):
    """Parses without the process that made them."""
    return [{**value, "pid": 0} for value in values]


def _job(tmp_path, monkeypatch, labels=("a", "b"), failures=None, workers=4, name="job"):
    """``(root, result)`` of a job of the stub harness, built by real library workers."""
    harness.install(monkeypatch, labels)
    harness.steer(monkeypatch, 0, failures)
    result = harness.build(tmp_path / name / "job", workers)
    return Path(result["out_dir"]), result


def _thaw(root):
    """Undo the freeze of a test's own job, which is writable again and without the freeze files."""
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    for name in FILES:
        (root / name).unlink(missing_ok=True)


def _sealed(root):
    """The job record the build wrote and its sha256, which is what its freeze was given."""
    data = (root / freeze.JOB).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _state(root):
    """The bytes of the freeze files, and the mode of everything in the job."""
    files = {name: (root / name).read_bytes() for name in FILES if (root / name).exists()}
    modes = {
        path.relative_to(root).as_posix(): stat.S_IMODE(path.stat().st_mode)
        for path in sorted(root.rglob("*"))
    }
    return files, modes


def _refreeze(root, workers):
    """``(outcome, freeze files, modes)`` of freezing the job again from its record, with
    the check processes ``workers`` states."""
    _thaw(root)
    result, sha256 = _sealed(root)
    with _stating(workers):
        return freeze.freeze(root, result, sha256), *_state(root)


def _refusal(root, workers):
    """Why the job's freeze is refused; nothing may be written or made read-only."""
    _thaw(root)
    result, sha256 = _sealed(root)
    before = _state(root)
    with _stating(workers), pytest.raises(freeze.FreezeError) as refused:
        freeze.freeze(root, result, sha256)
    assert _state(root) == before and not before[0]
    return str(refused.value)


def _row(root, label, layout):
    rows = _sealed(root)[0]["libraries"]
    return next(row for row in rows if (row["type"], row["layout"]) == (label, layout))


def _record(root, label, layout):
    return Path(_row(root, label, layout)["logic_file"]).parent / f"record_{layout}.json"


def _notes(tmp_path, name="notes"):
    notes = tmp_path / name
    notes.mkdir(exist_ok=True)
    return notes


def _ran(notes):
    """The processes that noted a parse, and the notes removed."""
    found = {int(note.name) for note in notes.iterdir()}
    for note in notes.iterdir():
        note.unlink()
    return found


def _until(condition):
    """Wait, up to ``WAIT`` seconds, until ``condition()`` holds; whether it does."""
    deadline = time.monotonic() + WAIT
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(condition())


@contextlib.contextmanager
def _threads(*targets):
    """A thread per target, for the test to start; the started ones are joined at the end
    and none may be left running."""
    threads = [threading.Thread(target=target, daemon=True) for target in targets]
    try:
        yield threads
    finally:
        for thread in threads:
            if thread.ident is not None:
                thread.join(WAIT)
        assert not any(thread.is_alive() for thread in threads)


@contextlib.contextmanager
def _no_pool(monkeypatch):
    """Within the block no pool of check processes may be made."""
    with monkeypatch.context() as patched:
        patched.setattr(
            concurrent.futures,
            "ProcessPoolExecutor",
            lambda *_, **__: pytest.fail("a pool of check processes was made"),
        )
        yield


def _unreported(active):
    """Assert what the session's audit holds after a pool of check processes failed. Every
    process of it is there, not complete, with the refusal that says so, and the audit is not
    clean."""
    children = active.children.values()
    assert children and not any(child["complete"] for child in children)
    assert [child["violations"] for child in children] == [1] * len(children)
    refusals = [{**coverage.UNREPORTED, "pid": pid} for pid in active.children]
    assert sorted(active.violations, key=lambda refusal: refusal["pid"]) == sorted(
        refusals, key=lambda refusal: refusal["pid"]
    )
    assert active.report()["clean"] is False


def _saved(value):
    """``value`` as the driver saves a job record, which two gates must agree on to the letter."""
    return json.dumps(value, indent=1, default=str)


# --- the loop reads ahead and judges in turn ---------------------------------------------------


def test_nothing_stated_is_the_plain_loop(tmp_path, monkeypatch, made):
    files = _files(tmp_path, [b"zero", b"one", b"two"])
    here = [cases.parse(path.read_bytes()) for path in files]
    stated = [
        contextlib.nullcontext(),
        coverage.checking(4),  # not in a build of the driver's command line
        coverage.beside(),  # no check processes stated
        _stating(1),  # one process is this one
    ]
    with _no_pool(monkeypatch):
        for state in stated:
            events = []
            with state:
                assert _loop(files, events=events) == here
            assert events == _plain_order(files)
        with _stating(4):
            # A loop inside a loop is not read ahead.
            assert _loop(files[:1], body=lambda path: _loop(files[1:])) == here[:1]
            with monkeypatch.context() as patched:
                # A Python whose pool can wait for ever on a process that died gives the plain loop.
                patched.setattr(coverage, "POOLED_PYTHON", (99, 0))
                assert _loop(files) == here
            with monkeypatch.context() as patched:
                # A pipe that holds less than the usual gives the plain loop.
                patched.setattr(coverage, "_pipe_bytes", lambda: 4096)
                assert _loop(files) == here
            with monkeypatch.context() as patched:
                # More to send a new process at its start than half a pipe gives the plain loop.
                patched.setattr(sys, "argv", [*sys.argv, "x" * coverage.PIPE_BYTES])
                assert not coverage.poolable() and _loop(files) == here
            with monkeypatch.context() as patched:
                # The signal a pool ends its processes with is ignored here, so it would
                # be in a new process, which gives the plain loop.
                patched.setattr(signal, "getsignal", lambda number: signal.SIG_IGN)
                assert not coverage.poolable() and _loop(files) == here
            # That signal blocked on this thread, inherited by a new process, gives the plain loop.
            before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            try:
                assert not coverage.poolable() and _loop(files) == here
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, before)
    assert not any(made)


@pooled
def test_a_pool_has_no_more_processes_than_a_pipe_holds_their_last_messages(
    tmp_path, monkeypatch, made, pools
):
    files = _files(tmp_path, [f"file {index}".encode() for index in range(8)])
    # The smallest pipe, one page, holds the last messages of 128 processes.
    assert coverage.MOST == 4096 // coverage.EXIT_BYTES == 128 and coverage.EXIT_BYTES > 21
    monkeypatch.setattr(coverage, "MOST", 3)
    with _stating(8):
        _loop(files)
    assert pools == [3] and made == [True] * 8


@pooled
@pytest.mark.parametrize("count", [2, 3, 8, 20])
def test_a_loop_reads_ahead_and_judges_every_item_in_its_turn(tmp_path, made, pools, count):
    contents = [f"file {index}".encode() for index in range(12)]
    files, events = _files(tmp_path, contents), []
    with _stating(count):
        found = _loop(files, events=events)
    # Every parse is the one of the file's bytes, made by a check process.
    assert _anywhere(found) == _anywhere(cases.parse(data) for data in contents)
    pids = {value["pid"] for value in found}
    assert os.getpid() not in pids and 1 <= len(pids) <= min(count, 12)
    assert made == [True] * 12 and pools == [min(count, 12)]
    # The files are read once, in their order; judged in their order; and never more than
    # one per check process is read and not yet judged.
    names = [path.name for path in files]
    assert [name for step, name in events if step == "read"] == names
    assert [name for step, name in events if step == "judged"] == names
    read = 0
    for step, name in events:
        if step == "read":
            read += 1
        else:
            assert names.index(name) < read <= names.index(name) + min(count, 12)


@pooled
def test_the_parse_is_of_what_the_loop_read(tmp_path, made):
    files = _files(tmp_path, [b"zero", b"one", b"two", b"three"])

    def body(path):  # the third file has been read ahead, so what it holds later is not read
        if path == files[0]:
            files[2].write_bytes(b"changed since")

    with _stating(3):
        found = _loop(files, body=body)
    assert found[2]["sha256"] == hashlib.sha256(b"two").hexdigest() and made == [True] * 4


@pooled
def test_an_error_of_a_read_is_raised_at_its_turn_and_ends_the_reading(tmp_path, made):
    files = _files(tmp_path, [b"zero", b"one", b"two", b"three", b"four", b"five"])
    files[3].unlink()

    def run(workers):
        events = []
        with _stating(workers), pytest.raises(FileNotFoundError) as error:
            _loop(files, events=events)
        reads = [name for step, name in events if step == "read"]
        return reads, [name for step, name in events if step == "judged"], str(error.value)

    serial = run(None)
    assert serial[:2] == (["0.yaml", "1.yaml", "2.yaml", "3.yaml"], ["0.yaml", "1.yaml", "2.yaml"])
    # With check processes the reads and the items judged before the error are the same.
    assert run(2) == serial and run(6) == serial
    assert made == [False] * 3 + [True] * 6


@pooled
def test_an_error_of_a_judgement_leaves_at_most_one_item_per_process_read(tmp_path):
    files = _files(tmp_path, [f"file {index}".encode() for index in range(10)])

    def refuse(path):
        if path == files[2]:
            raise ValueError("refused here")

    def run(workers):
        events = []
        with _stating(workers), pytest.raises(ValueError, match="refused here"):
            _loop(files, events=events, body=refuse)
        assert multiprocessing.active_children() == []  # the processes were let go
        reads = [name for step, name in events if step == "read"]
        return reads, [name for step, name in events if step == "judged"]

    serial = run(None)
    assert serial == ([f"{index}.yaml" for index in range(3)],) * 2
    pooled = run(3)
    assert pooled[1] == serial[1] and pooled[0] == [f"{index}.yaml" for index in range(5)]


@pooled
def test_a_parse_a_check_process_cannot_give_is_made_in_place(tmp_path, made):
    contents = [b"plain", b"lambda", b"set", b"nan", b"thing", b"plain too"]
    files = _files(tmp_path, contents)
    with _stating(3):
        found = _loop(files)
    # What cannot be sent, a set (it would come back in another order), a NaN (it would
    # come back as another object) and a value of any other type are made by this process.
    assert made == [True, False, False, False, False, True]
    assert found[1]() == os.getpid() and found[2] == [{os.getpid(), -1}]
    assert found[3]["pid"] == os.getpid() and found[4] == cases.Thing(os.getpid())
    assert found[0]["pid"] != os.getpid() and found[5]["pid"] != os.getpid()
    # A parse that raises is raised by this process, with its own words.
    failing = _files(tmp_path, [b"fine", b"raise it", b"never judged"], name="failing")
    with _stating(3), pytest.raises(ValueError, match=f"in process {os.getpid()}"):
        _loop(failing)
    # With a parse function that cannot be sent, every parse is made here.
    del made[:]
    with _stating(3):
        assert _loop(files[:1] * 3, parse=lambda data: len(data)) == [5, 5, 5]
    assert made == [False] * 3


def test_only_a_plain_parse_is_taken_from_a_check_process():
    nan, looped = float("nan"), [1]
    looped.append(looped)
    zone = datetime.timezone(datetime.timedelta(hours=1))
    plain = [
        None,
        True,
        7,
        1 << 80,
        2.5,
        float("inf"),
        "text",
        b"bytes",
        [],
        {},
        (),
        [1, [2, (3, {"key": [4.0, None]})]],
        {1: "one", (2, 3): None, "more": {"deep": [b"x"]}},
        looped,
    ]
    for value in plain:
        assert coverage._plain(value), value

    class Text(str):
        pass

    other = [
        {1},
        frozenset(),
        nan,
        [1, [nan]],
        {"key": {2}},
        {nan: 1},
        (1, {3}),
        object(),
        Text("text"),
        bytearray(b"bytes"),
        {"key": cases.Thing(1)},
        3 + 4j,
        datetime.date(2026, 12, 25),  # pickled as whatever is registered to reduce it
        [datetime.datetime(2026, 12, 25, 12, tzinfo=zone)],
    ]
    for value in other:
        assert not coverage._plain(value), value


def test_a_loader_is_told_by_all_it_holds_in_its_order():
    told = coverage._described
    assert told({1: "a"}) != told({1: "b"}) and told({1: 2, 3: 4}) != told({3: 4, 1: 2})
    assert told([re.compile("x")]) != told([re.compile("x", re.IGNORECASE)])
    assert told({(1, yaml.ScalarNode): "tag"}) != told({(1, yaml.MappingNode): "tag"})
    assert told({"b", "a"}) == told({"a", "b"}) and told(yaml.load) == told(yaml.load)
    # PyYAML's own functions are told by their code; another module's, a function that
    # closes over something and an object of another kind cannot be told.
    own = yaml.constructor.SafeConstructor.construct_yaml_int
    assert "construct_yaml_int" in told(own) and told(own) != told(yaml.safe_load)

    class Table(dict):
        pass

    others = (
        cases.parse,
        functools.wraps(own)(lambda *given: own(*given)),
        object(),
        cases.Thing,  # a class that is neither PyYAML's nor a builtin
        Table(a=1),  # a table of another type than dict
        {"tag": len},  # what the interpreter provides, where a loader's own code belongs
    )
    for other in others:
        with pytest.raises(coverage._Unverifiable):
            told(other)
    assert told(dict) == "class builtins.dict" and "ScalarNode" in told(yaml.ScalarNode)
    assert "native" in told(len, native=True)
    # PyYAML as it is installed can be told, and is told the same every time.
    assert coverage._parser() == coverage._fingerprint() == coverage._fingerprint()


@pooled
def test_a_parse_made_by_another_parser_is_not_taken(tmp_path, monkeypatch, made):
    files = _files(tmp_path, [b"zero", b"one", b"two"])
    here = [cases.parse(path.read_bytes()) for path in files]
    constructors, own = yaml.SafeLoader.yaml_constructors, yaml.constructor.SafeConstructor
    integer = "tag:yaml.org,2002:int"
    # Under its name and in its module, a function that does something else.
    forged = types.FunctionType(
        own.construct_yaml_float.__code__, vars(yaml.constructor), "construct_yaml_int"
    )
    forged.__qualname__ = own.construct_yaml_int.__qualname__
    loaders = {
        # A constructor a new process does not have.
        "another tag": {**constructors, "!thing": lambda loader, node: None},
        # What a class used as a constructor makes of a node cannot be told.
        "a class": {**constructors, "!thing": cases.Thing},
        # The integer constructor wrapped, under its own name.
        "wrapped": {
            **constructors,
            integer: functools.wraps(own.construct_yaml_int)(
                lambda *given: own.construct_yaml_int(*given)
            ),
        },
        "forged": {**constructors, integer: forged},
    }
    path = ((yaml.MappingNode, "NoSuchKey"),)
    for name, table in loaders.items():
        with monkeypatch.context() as patched:
            patched.setattr(yaml.SafeLoader, "yaml_constructors", table)
            assert (coverage._fingerprint() is None) == (name != "forged"), name
            with _stating(3):
                assert _loop(files) == here, name
    with monkeypatch.context() as patched:
        # A path resolver a new process does not have.
        patched.setattr(yaml.SafeLoader, "yaml_path_resolvers", {(path, yaml.MappingNode): integer})
        with _stating(3):
            assert _loop(files) == here
    assert made == [False] * 15
    with _stating(3):
        assert _anywhere(_loop(files)) == _anywhere(here)
    assert made[15:] == [True] * 3


def test_a_check_process_whose_parser_cannot_be_told_does_not_parse(monkeypatch):
    parsed = []

    def parse(data):
        parsed.append(data)
        return len(data)

    answer, audit = coverage._answer(None, parse, b"data", 100)
    assert parsed == [b"data"] and answer[0] == coverage._fingerprint() and not audit["violations"]
    # With a loader that has a constructor that is not PyYAML's, nothing is parsed or answered.
    table = {**yaml.SafeLoader.yaml_constructors, "!thing": cases.Thing}
    monkeypatch.setattr(yaml.SafeLoader, "yaml_constructors", table)
    assert coverage._answer(None, parse, b"more", 100)[0] is None and parsed == [b"data"]


class _Audit:
    """A session guard that lists what it is given to count."""

    def __init__(self):
        self.counted = []

    def absorb(self, pid, events, paths, violations, complete=None):
        self.counted.append((pid, events, list(paths), list(violations), complete))


def _process():
    return types.SimpleNamespace(close=lambda: None, exitcode=None)


def _audit(pid, paths):
    return {"pid": pid, "events": len(paths), "paths": paths, "violations": []}


def test_a_pool_that_fails_counts_what_was_checked_and_says_what_was_not():
    from concurrent.futures.process import BrokenProcessPool

    done, late, died, queued = (concurrent.futures.Future() for _ in range(4))
    ended = []

    class Pool:
        _processes = {7: _process(), 9: _process()}

        def shutdown(self, **options):
            ended.append(options)
            # A parse that was being made is done while the pool ends, and its audit comes then.
            late.set_result((None, _audit(7, ["b", "c"])))
            queued.cancel()

    done.set_result((("a parser", b"pickled"), _audit(7, ["a", "b"])))
    died.set_exception(BrokenProcessPool("a process died"))
    audit = _Audit()
    with _stating(2), coverage.window(cases.parse, 4) as ahead:
        ahead.pool, ahead.guard, ahead.count = Pool(), audit, 2
        ahead.pending, ahead.unreported = {done: 10, late: 10, died: 10, queued: 10}, 4
        ahead.collect()
        assert ahead.pool is None and ahead.over and not ahead.pending and not ahead.answers
        assert ahead.unreported == 1  # the parse that was being made when its process died
    unreported = [dict(coverage.UNREPORTED)]
    assert audit.counted == [
        (7, 2, ["a", "b"], [], None),  # the parse that was done
        (7, 0, [], [], False),  # the processes the pool had, not complete
        (9, 0, [], [], False),
        # The parse done while the pool ended; a path its process already reported is
        # counted once for that process.
        (7, 2, ["c"], [], None),
        # One parse did not report, so each process may have checked more than came back,
        # and the audit is not clean.
        (7, 0, [], unreported, None),
        (9, 0, [], unreported, None),
    ]
    assert ended == [{"wait": True, "cancel_futures": True}]


def test_a_pool_that_fails_with_every_parse_reported_leaves_the_audit_clean():
    from concurrent.futures.process import BrokenProcessPool

    done, woken = concurrent.futures.Future(), concurrent.futures.Future()

    class Pool:
        _processes = {7: _process()}

        def shutdown(self, **options):
            pass

    done.set_result((("a parser", b"pickled"), _audit(7, ["a"])))
    woken.set_exception(BrokenProcessPool("a process died"))  # found by a wake-up call
    audit = _Audit()
    with _stating(2), coverage.window(cases.parse, 4) as ahead:
        ahead.pool, ahead.guard, ahead.count = Pool(), audit, 2
        ahead.pending, ahead.unreported = {done: 10, woken: None}, 1
        ahead.collect()
        assert ahead.pool is None and ahead.over and ahead.unreported == 0
    # Nothing a guard checked is missing, so the process is not complete and there is no refusal.
    assert audit.counted == [(7, 1, ["a"], [], None), (7, 0, [], [], False)]


def test_a_call_that_fails_leaves_the_process_it_started_in_the_audit():
    class Pool:
        def __init__(self):
            self._processes = {}

        def submit(self, *given):  # a process is started, then the call fails
            self._processes[11] = _process()
            raise OSError(11, "Resource temporarily unavailable")

        def shutdown(self, **options):
            pass

    audit = _Audit()
    with _stating(2), coverage.window(cases.parse, 4) as ahead:
        ahead.pool, ahead.guard, ahead.count = Pool(), audit, 2
        ahead.stock = coverage._fingerprint()
        assert ahead.hand(b"data") is None and ahead.pool is None and ahead.over
    assert audit.counted == [
        (11, 0, [], [], False),
        (11, 0, [], [dict(coverage.UNREPORTED)], None),
    ]


def test_a_freeze_beside_a_coverage_module_that_is_being_imported_is_the_plain_one(monkeypatch):
    # Another thread has put the module in place and not yet run it.
    unready = types.ModuleType("kintsugi.advisor.zeroshot.coverage")
    monkeypatch.setitem(sys.modules, "kintsugi.advisor.zeroshot.coverage", unready)
    assert freeze._beside([]) is False


@pooled
def test_a_parse_made_under_another_limit_on_digits_is_not_taken(tmp_path, made):
    # A logic file with an integer of 641 digits in a field nothing reads.
    data = b"Solutions:\n- {SolutionUID: one}\nIgnored: " + b"7" * 641 + b"\n"
    files = _files(tmp_path, [data, b"Solutions:\n- {SolutionUID: two}\n"])
    limit = sys.get_int_max_str_digits()
    if 0 < limit < 641:
        pytest.skip("this interpreter's limit on the digits of an integer is below 641")

    def run(workers):
        with _stating(workers), pytest.raises(ValueError) as error:
            _loop(files, parse=freeze._solutions_in)
        return str(error.value)

    try:
        with _stating(2):  # under the limit a new process has, parsed by check processes
            assert _loop(files, parse=freeze._solutions_in) == [["one"], ["two"]]
        assert made == [True, True]
        sys.set_int_max_str_digits(640)  # this process's limit alone, as an option sets it
        serial = run(None)
        assert "640" in serial and run(2) == serial
    finally:
        sys.set_int_max_str_digits(limit)
    assert made == [True, True, False, False]  # by check processes; then here, twice


@pooled
def test_a_check_process_parses_no_deeper_than_this_process_could(tmp_path, made):
    limit = sys.getrecursionlimit()

    def run(depths, name):
        files = _files(tmp_path, [f"deep {depth}".encode() for depth in depths], name=name)
        with _stating(2):
            return _loop(files)

    try:
        sys.setrecursionlimit(coverage._depth() + 300)
        # 100 frames fit a check process's room. 280 fit this process, not the room kept
        # back from a check process (``coverage.RESERVE``), so they are parsed here.
        assert run([100, 280], "fits") == [100, 280]
        assert made == [True, False]
        with pytest.raises(RecursionError):  # too deep for either, so the error is this process's
            run([400, 100], "deep")
    finally:
        sys.setrecursionlimit(limit)
    assert made == [True, False, False]


@pooled
def test_a_check_process_that_dies_leaves_the_rest_to_this_process(tmp_path, made):
    marker = tmp_path / "never"
    contents = [b"zero", f"wait {marker}\n1".encode(), b"die", b"three", b"four", b"five"]
    files = _files(tmp_path, contents)
    here = _anywhere(cases.parse(data) for data in contents)
    with fakes.session(tmp_path) as active, _stating(3):
        found = _loop(files)
    # The second parse waits in its process and the third ends its process. From the second
    # item on every parse is this process's own, and the loop is the plain one from there.
    assert _anywhere(found) == here and made[1:] == [False] * 5
    assert {value["pid"] for value in found[1:]} == {os.getpid()}
    # The processes of a pool in which one died stay not complete in the session's audit,
    # and each may have checked more than it reported, so the audit is not clean.
    _unreported(active)


def test_a_pool_that_cannot_be_made_or_started_leaves_the_plain_loop(tmp_path, monkeypatch, made):
    files = _files(tmp_path, [b"zero", b"one", b"two"])
    here = [cases.parse(path.read_bytes()) for path in files]

    def unmade(*_, **__):
        raise OSError(24, "Too many open files")

    class Unstarted(concurrent.futures.ProcessPoolExecutor):
        def submit(self, function, /, *args, **options):
            raise OSError(11, "Resource temporarily unavailable")

    for pool in (unmade, Unstarted):
        with monkeypatch.context() as patched:
            patched.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
            events = []
            with _stating(4):
                assert _loop(files, events=events) == here
            assert events == _plain_order(files)
    assert made == [False] * 6


@pooled
def test_leaving_a_loop_waits_for_the_parses_being_made(tmp_path, monkeypatch):
    notes = _notes(tmp_path)
    marker = notes / "go"
    waiting = [f"wait {marker}\n{index}".encode() for index in (1, 2)]
    files = _files(tmp_path, [b"zero", *waiting, b"three", b"four", b"five"])
    started = lambda: len(list(notes.glob("started-*")))  # noqa: E731
    raised, leaving, end = [], threading.Event(), coverage._Window.end

    def watched(self):
        leaving.set()
        return end(self)

    monkeypatch.setattr(coverage._Window, "end", watched)

    def refuse(path):  # once both of the other parses are being made
        assert _until(lambda: started() == 2)
        raise ValueError("refused then")

    def loop():
        try:
            with _stating(3):
                _loop(files, body=refuse)
        except ValueError as error:
            raised.append(str(error))

    with _threads(loop) as (thread,):
        try:
            thread.start()
            # The first item is refused while two parses are being made. The loop is being
            # left. It is left only when both have ended, and neither process is ended.
            assert leaving.wait(WAIT) and started() == 2
            assert thread.is_alive() and not raised
            assert len(list(notes.glob("ended-*"))) == 0
        finally:
            cases.note(str(notes), "go")
    assert raised == ["refused then"]
    assert len(list(notes.glob("ended-*"))) == 2


@pooled
def test_a_cancelled_job_lets_its_check_processes_go(tmp_path, made):
    contents = [f"file {index}".encode() for index in range(8)]
    files, flag, children = _files(tmp_path, contents), [], []

    def body(path):
        if path == files[2]:
            flag.append("cancelled")
        if path in files[3:]:
            children.append(multiprocessing.active_children())

    with _stating(3, cancelled=lambda: bool(flag)):
        found = _loop(files, body=body)
    # Every item is judged all the same. From the flag on nothing is handed out and nothing
    # is taken, also not of the parses that were being made; the processes are gone when
    # the next item is judged, and the rest is parsed here.
    assert _anywhere(found) == _anywhere(cases.parse(data) for data in contents)
    assert made == [True] * 3 + [False] * 5
    assert children == [[]] * 5
    assert {value["pid"] for value in found[3:]} == {os.getpid()}


@pooled
def test_a_job_cancelled_while_its_loop_waits_for_slots_starts_no_process(
    tmp_path, monkeypatch, machine, grants, pools
):
    shared = budget_module.Budget(2)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    files, flag, found = _files(tmp_path, [b"zero", b"one", b"two"]), [], {}

    def loop():
        with _stating(shared.slots, cancelled=lambda: bool(flag)):
            found["parses"] = _loop(files)

    with _threads(loop) as (thread,):
        with shared.slots() as held:  # a build that holds both slots
            assert held == 2
            thread.start()
            assert _until(lambda: len(shared._claims) == 1)  # the loop's claim waits
            flag.append("cancelled")
    # Granted the slots after the flag was set, the loop gives them back and parses here.
    assert found["parses"] == [cases.parse(path.read_bytes()) for path in files]
    assert pools == [] and grants[-1] == [3, 2, 2, 0] and shared._used == 0


@pooled
def test_a_clean_loop_opens_every_file_once_with_or_without_check_processes(tmp_path, made):
    files = _files(tmp_path, [f"file {index}".encode() for index in range(6)])
    opened = []
    for workers in (None, 3):
        with fakes.session(tmp_path) as active:
            with _stating(workers):
                _loop(files)
        opened.append({path.name: active.accessed.get(str(path)) for path in files})
        assert not active.violations
        # No other name of a file of the loop is in the audit, and every check process
        # reported all it opened, and none of them opened a file of the loop.
        assert not [path for path in active.accessed if path.startswith("/proc/self/fd")]
        if workers:
            assert active.children and all(c["complete"] for c in active.children.values())
    assert opened[0] == opened[1] and set(opened[0].values()) == {1}
    assert made == [False] * 6 + [True] * 6


@pooled
def test_a_budget_lends_its_slots_once_the_loop_has_read_enough(
    tmp_path, monkeypatch, machine, grants, made, pools
):
    budget = budget_module.Budget(None)
    files = _files(tmp_path, [b"x" * 100] * 6)

    def claim(most):  # as a build claims, within its own worker count
        return budget.slots(min(most, 4))

    # With less than ``POOLED_BYTES`` read, nothing is claimed and no process is made.
    with _stating(claim), _no_pool(monkeypatch):
        _loop(files)
    assert grants == [] and made == [False] * 6
    # The second file reaches it. The claim is for the files left, within the build's
    # count; it is held while the loop runs and given back when it is left.
    monkeypatch.setattr(coverage, "POOLED_BYTES", 150)
    del made[:]
    events = []
    with _stating(claim):
        _loop(files, events=events)
    assert grants == [[4, 4, 4, 0]] and pools == [4]
    assert made == [False] + [True] * 5
    assert events[:3] == [("read", "0.yaml"), ("judged", "0.yaml"), ("read", "1.yaml")]
    # Given back after an error too. One slot granted is this process, so no pool is made.
    with _stating(claim), pytest.raises(ValueError, match="no parse"):
        _loop(_files(tmp_path, [b"x" * 200, b"raise", b"x"], name="failing"))
    assert grants[1:] == [[3, 3, 3, 0]] and budget._used == 0
    single = budget_module.Budget(1)
    with _stating(single.slots), _no_pool(monkeypatch):
        _loop(files)
    assert grants[2:] == [[5, 1, 1, 0]]


@pooled
def test_a_loop_waits_for_a_slot_and_holds_it_until_it_is_left(tmp_path, monkeypatch, machine):
    shared = budget_module.Budget(2)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    notes = _notes(tmp_path)
    marker = notes / "go"
    files = _files(tmp_path, [f"wait {marker}\n{index}".encode() for index in (0, 1)])
    started = lambda: len(list(notes.glob("started-*")))  # noqa: E731
    found = {}

    def loop():
        with _stating(shared.slots):
            found["parses"] = _loop(files)

    def another_build():
        try:
            with shared.slots(1):
                found["ended before"] = len(list(notes.glob("ended-*")))
        finally:
            cases.note(str(notes), "go")

    with _threads(loop, another_build) as (first, other):
        try:
            with shared.slots() as held:  # a build that holds both slots
                assert held == 2
                first.start()
                assert _until(lambda: len(shared._claims) == 1)  # the loop's claim waits
                assert started() == 0 and "parses" not in found
            # Given the slots, both parses are being made. A build that asks for one slot
            # then waits as long as they are, although they do nothing but wait themselves.
            assert _until(lambda: started() == 2)
            other.start()
            assert _until(lambda: len(shared._claims) == 1)
            assert "ended before" not in found
        finally:
            cases.note(str(notes), "go")
    # It was granted its slot only when both parses had ended and the loop was left.
    assert found["ended before"] == 2
    assert os.getpid() not in {value["pid"] for value in found["parses"]}


def test_what_is_stated_is_stated_on_its_thread_only(tmp_path, monkeypatch):
    files = _files(tmp_path, [b"zero", b"one", b"two"])
    here = [cases.parse(path.read_bytes()) for path in files]
    found = {}

    def elsewhere():
        found["stated"] = coverage.stated()
        found["parses"] = _loop(files)

    with _stating(3):
        assert coverage.stated()
        with _threads(elsewhere) as (thread,):
            thread.start()
            thread.join(WAIT)
        with coverage.checking(None):  # a build with one worker states none
            assert not coverage.stated()
        assert coverage.stated()
    assert found == {"stated": False, "parses": here}
    # What was stated before is stated again after a block, also one left by an error.
    with pytest.raises(ValueError), _stating(3):
        raise ValueError("left")
    with _no_pool(monkeypatch):
        assert _loop(files) == here


# --- the freeze --------------------------------------------------------------------------------


@pooled
def test_a_freeze_is_the_same_bytes_with_its_parses_made_beside_it(tmp_path, monkeypatch, made):
    root, result = _job(tmp_path, monkeypatch, LABELS)
    built = (result["freeze"], *_state(root))
    assert result["freeze"]["status"] == "frozen" and built[1].keys() == set(FILES)
    assert stat.S_IMODE((root / freeze.RECORD).stat().st_mode) & 0o222 == 0
    notes = _notes(tmp_path)
    monkeypatch.setattr(freeze, "_solutions_in", cases.solutions)
    cases.steer(monkeypatch, {"notes": str(notes)})
    for workers in (None, 1, 2, 5):
        assert _refreeze(root, workers) == built, workers
        assert freeze.verify(root)["status"] == "verified"
        # Parsed here, or every published logic file by a check process.
        ran = _ran(notes)
        assert ran == {os.getpid()} if workers in (None, 1) else ran and os.getpid() not in ran
    assert made == [False] * 8 + [True] * 16  # eight published libraries each time
    # Rows that cannot be counted are not read ahead; the freeze is the same.
    _thaw(root)
    record, sha256 = _sealed(root)
    record["libraries"] = iter(record["libraries"])
    with _stating(3), _no_pool(monkeypatch):
        assert (freeze.freeze(root, record, sha256), *_state(root)) == built
    # An edited library is still caught by verification.
    logic = Path(_row(root, "a", "NN")["logic_file"])
    logic.chmod(0o644)
    logic.write_bytes(logic.read_bytes() + b"# edited\n")
    assert freeze.verify(root)["status"] == "mismatch"


@pooled
def test_a_freeze_of_base_and_mx_libraries_is_the_same_bytes(tmp_path, monkeypatch):
    root = (tmp_path / "job").resolve()
    work, label = fakes.worker(), "f8->b8/f32"
    plans = [
        {"case": f"{label} {layout} {MX_MODE}+{MX_MODE} column/column", "base": False}
        for layout in ("TN", "TT")
    ]
    records = [work(ARCH, label, layout, root, [], {}) for layout in LAYOUTS]
    records += [
        work(ARCH, label, plan["case"].split(" ")[1], root, [], {"mx": plan}) for plan in plans
    ]
    rows = [driver._summary(record) for record in records]
    result = {
        "arch": ARCH,
        "libraries": [row for row in rows if not row["mx"]],
        "mx_libraries": [row for row in rows if row["mx"]],
        "written": {name: sha for record in records for name, sha in record["written"].items()},
        "coverage": {"passes": True, "reasons": []},
    }
    data = (json.dumps(result, indent=1) + "\n").encode()
    (root / freeze.JOB).write_bytes(data)
    sha256, states, notes = hashlib.sha256(data).hexdigest(), [], _notes(tmp_path)
    monkeypatch.setattr(freeze, "_solutions_in", cases.solutions)
    cases.steer(monkeypatch, {"notes": str(notes)})
    for workers in (None, 2, 6):
        with _stating(workers):
            states.append((freeze.freeze(root, result, sha256), *_state(root)))
        assert freeze.verify(root)["status"] == "verified"
        ran = _ran(notes)
        assert ran == {os.getpid()} if workers is None else ran and os.getpid() not in ran
        _thaw(root)
    assert states[1] == states[0] and states[2] == states[0]
    frozen = json.loads(states[0][1][freeze.RECORD])
    assert len(frozen["published"]) == 4 and len(frozen["mx_published"]) == 2
    assert [item["mx"] for item in frozen["mx_published"]] == [plan["case"] for plan in plans]


def test_a_freeze_outside_a_command_line_build_makes_no_process(tmp_path, monkeypatch, grants):
    root, result = _job(tmp_path, monkeypatch)
    built = (result["freeze"], *_state(root))
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    with _no_pool(monkeypatch):
        assert _refreeze(root, None) == built
        _thaw(root)
        record, sha256 = _sealed(root)
        with coverage.checking(4):  # stated, but not under the driver's command line
            assert (freeze.freeze(root, record, sha256), *_state(root)) == built
    assert grants == []


def _damage(root, label, layout, kind):
    """Edit a published library after its worker returned, in one of the ways a freeze refuses."""
    logic = Path(_row(root, label, layout)["logic_file"])
    record = logic.parent / f"record_{layout}.json"
    audit = root / "audit" / f"{label}_{layout}.json"
    if kind == "bytes":
        logic.write_bytes(logic.read_bytes() + b"# edited\n")
    elif kind == "record":
        record.unlink()
    elif kind == "kernels":
        stored = json.loads(record.read_text())
        stored["kernels"] = stored["kernels"][:-1]
        record.write_text(json.dumps(stored))
    else:
        stored = json.loads(audit.read_text())
        audit.write_text(json.dumps(dict(stored, clean=False)))


@pytest.mark.parametrize(
    "kind, reason",
    [
        ("bytes", "the file's bytes are not the ones the worker validated and published"),
        ("record", "unreadable record, audit or logic file: [Errno 2] No such file or directory"),
        ("kernels", "the kernel counts of the row, the worker record and its kernel list differ"),
        ("audit", "the worker's file-read audit is not clean"),
    ],
)
def test_a_refused_freeze_is_refused_the_same_with_check_processes(
    tmp_path, monkeypatch, kind, reason
):
    root, _ = _job(tmp_path, monkeypatch)
    _thaw(root)
    for label, layout in (("a", "NT"), ("b", "TT")):  # the second library and the last
        _damage(root, label, layout, kind)
    serial = _refusal(root, None)
    assert serial.startswith(f"a NT: {reason}")
    for workers in (2, 8):
        assert _refusal(root, workers) == serial, workers


@pytest.mark.parametrize("kind", ["record", "logic"])
def test_an_error_that_is_no_refusal_is_the_same_error(tmp_path, monkeypatch, kind):
    root, _ = _job(tmp_path, monkeypatch)
    _thaw(root)
    logic = Path(_row(root, "a", "NT")["logic_file"])
    if kind == "record":
        (logic.parent / "record_NT.json").write_text("[]")  # no record of a library
    else:
        logic.write_text("Solutions: [1, 2\n")  # not YAML
    result, sha256 = _sealed(root)
    raised = []
    for workers in (None, 3):
        with _stating(workers), pytest.raises((AttributeError, yaml.YAMLError)) as error:
            freeze.freeze(root, result, sha256)
        raised.append((type(error.value), str(error.value)))
        assert not any((root / name).exists() for name in FILES)
    assert raised[0] == raised[1] and raised[0][1]


@pooled
def test_a_refused_freeze_has_read_at_most_one_row_per_process_more(tmp_path, monkeypatch):
    root, result = _job(tmp_path, monkeypatch)  # eight rows, a NN, a NT, a TN, a TT, then b's
    _thaw(root)
    kept = _record(root, "a", "NT").read_bytes()
    logic = {
        f"{row['type']} {row['layout']}": str(Path(row["logic_file"]).resolve())
        for row in result["libraries"]
    }
    rows = list(logic)
    assert rows == [f"{label} {layout}" for label in ("a", "b") for layout in LAYOUTS]

    def refused(workers):
        """The refusal, and the rows whose logic file the session's audit says was opened."""
        with fakes.session(tmp_path) as active:
            refusal = _refusal(root, workers)
        assert not active.violations
        return refusal, [name for name in rows if logic[name] in active.accessed]

    # The second row cannot be read, and nothing is read after it, with or without processes.
    _record(root, "a", "NT").unlink()
    serial = refused(None)
    assert serial[1] == rows[:2]
    assert refused(2) == serial and refused(8) == serial
    # The second row is refused when it is judged. By then the rows a process each could
    # be parsing have been read, and none after them.
    _record(root, "a", "NT").write_bytes(kept)
    _damage(root, "a", "NT", "kernels")
    serial = refused(None)
    assert serial[1] == rows[:2]
    assert refused(3) == (serial[0], rows[:4]) and refused(8) == (serial[0], rows)


@pooled
def test_a_file_changed_after_the_freeze_read_it_is_frozen_as_it_was_read(tmp_path, monkeypatch):
    root, _ = _job(tmp_path, monkeypatch)
    logic = Path(_row(root, "a", "TN")["logic_file"])
    kept, edited = tmp_path / "kept.yaml", tmp_path / "edited.yaml"
    kept.write_bytes(logic.read_bytes())
    document = yaml.safe_load(kept.read_text())
    document["Solutions"][0]["SolutionUID"] = "another"
    edited.write_text(yaml.safe_dump(document))
    assert freeze._solutions_in(edited.read_bytes()) != freeze._solutions_in(kept.read_bytes())
    monkeypatch.setattr(freeze, "_reconcile", cases.reconcile)
    change = [[str(edited), str(logic)]]

    def frozen(workers, when):
        """The freeze with other solutions put in the third row's file just before the row
        ``when`` is judged; and what verification then finds."""
        _thaw(root)
        logic.write_bytes(kept.read_bytes())
        cases.steer(monkeypatch, {"judged": {when: change}})
        result, sha256 = _sealed(root)
        with _stating(workers):
            outcome = freeze.freeze(root, result, sha256)
        return outcome, _state(root), freeze.verify(root)

    # Without check processes the third row is read when the second has been judged, so a
    # change made while the fourth is judged comes after its read. The freeze seals the
    # bytes it read and judged; verification finds the file changed.
    late = frozen(None, "a TT")
    assert late[0]["status"] == "frozen" and late[2]["status"] == "mismatch"
    # With three check processes the third row has been read when the first is judged, so a
    # change made then also comes after its read, and the freeze is that same freeze.
    assert frozen(3, "a NN") == late
    # The plain loop reads the file only after that change, so it judges what is there then.
    _thaw(root)
    logic.write_bytes(kept.read_bytes())
    cases.steer(monkeypatch, {"judged": {"a NN": change}})
    assert _refusal(root, None).startswith("a TN: the file's bytes are not the ones")


@pooled
def test_a_freeze_goes_on_in_this_process_when_a_check_process_dies(tmp_path, monkeypatch, made):
    root, result = _job(tmp_path, monkeypatch)
    built = (result["freeze"], *_state(root))
    logic = Path(_row(root, "a", "TN")["logic_file"])
    notes = _notes(tmp_path)
    monkeypatch.setattr(freeze, "_solutions_in", cases.solutions)
    cases.steer(
        monkeypatch,
        {"notes": str(notes), "die": [hashlib.sha256(logic.read_bytes()).hexdigest()]},
    )
    with fakes.session(tmp_path) as active:
        # The process that parses the third library's file ends, before or after the freeze
        # has taken other parses, and the freeze is the build's either way.
        assert _refreeze(root, 3) == built
    assert _ran(notes) and len(made) == 8 and made[2:] == [False] * 6
    _unreported(active)


def _helped(root, label, layout, pid=4242):
    """Make the library one that was built with a helper. Its worker's record lists the
    helper, whose audit is beside the worker's, and the job says both were written so."""
    record = _record(root, label, layout)
    helper = root / "audit" / f"{label}_{layout}.helper-1.json"
    helper.write_text(json.dumps({"clean": True, "violations": [], "pid": pid}))
    stored = json.loads(record.read_text())
    listed = {"helper": 1, "exit": 0, "pid": pid, "audit": {"file": str(helper)}}
    stored["file_read_audit"].update(helpers_expected=1, helpers=[listed], helpers_failed=None)
    record.write_text(json.dumps(stored))
    job = json.loads((root / freeze.JOB).read_text())
    for path in (record, helper):
        name = path.relative_to(root).as_posix()
        job["written"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / freeze.JOB).write_text(json.dumps(job, indent=1) + "\n")
    return helper


@pooled
def test_a_library_built_with_helpers_is_read_ahead_like_any_other(tmp_path, monkeypatch, made):
    root, _ = _job(tmp_path, monkeypatch)  # eight rows, a NN, a NT, a TN, a TT, then b's
    _thaw(root)
    helper = _helped(root, "a", "NT")  # its audit is read with the second row's own files
    logic = Path(_row(root, "a", "TN")["logic_file"])
    kept, edited = tmp_path / "kept.yaml", tmp_path / "edited.yaml"
    kept.write_bytes(logic.read_bytes())
    edited.write_bytes(kept.read_bytes() + b"# edited\n")
    # The job freezes the same with and without check processes; the helper's audit is one
    # of the files it seals.
    plain = _refreeze(root, None)
    assert plain[0]["status"] == "frozen" and helper.name in plain[1][freeze.RECORD].decode()
    with fakes.session(tmp_path) as active:
        assert _refreeze(root, 3) == plain
    # Every row is parsed by a check process. The one with the helper and the rows after
    # it are read ahead like the row before it.
    assert made == [True] * 8 and len(active.children) >= 1
    assert all(child["complete"] for child in active.children.values())
    monkeypatch.setattr(freeze, "_reconcile", cases.reconcile)
    change = [[str(edited), str(logic)]]

    def frozen(workers, when):
        """The freeze with the edited file put in the third row's place just before the
        row ``when`` is judged; and what verification then finds."""
        _thaw(root)
        logic.write_bytes(kept.read_bytes())
        cases.steer(monkeypatch, {"judged": {when: change}})
        result, sha256 = _sealed(root)
        with _stating(workers):
            outcome = freeze.freeze(root, result, sha256)
        return outcome, _state(root), freeze.verify(root)

    # Without check processes the third row is read when the second has been judged, so a
    # change made while the fourth is judged comes after its read. The freeze seals the
    # bytes it read and judged; verification finds the file changed.
    late = frozen(None, "a TT")
    assert late[0]["status"] == "frozen" and late[2]["status"] == "mismatch"
    # With three check processes the third row has been read when the second, the one with
    # the helper, is judged, so a change made then also comes after its read, and the freeze
    # is that same freeze. So it is past a row without helpers (the test above).
    assert frozen(3, "a NT") == late
    # The plain loop reads the file only after that change, so it judges what is there then.
    _thaw(root)
    logic.write_bytes(kept.read_bytes())
    cases.steer(monkeypatch, {"judged": {"a NT": change}})
    assert _refusal(root, None).startswith("a TN: the file's bytes are not the ones")
    # A file that has not been read by then is refused the same with check processes. Here
    # it is the eighth row's, changed while the second is judged. Three check processes have
    # read no further than the fourth row by then (the test of a refused freeze above), so
    # either loop reads it after the change.
    last = Path(_row(root, "b", "TT")["logic_file"])
    held, later = last.read_bytes(), tmp_path / "later.yaml"
    later.write_bytes(held + b"# edited\n")
    cases.steer(monkeypatch, {"judged": {"a NT": [[str(later), str(last)]]}})
    refusals = []
    for workers in (None, 3):
        _thaw(root)
        logic.write_bytes(kept.read_bytes())
        last.write_bytes(held)
        refusals.append(_refusal(root, workers))
    assert refusals[0].startswith("b TT: the file's bytes are not the ones")
    assert refusals[1] == refusals[0]


@pooled
def test_a_file_that_is_a_link_to_a_check_process_s_pipe_is_read_as_without_one(
    tmp_path, monkeypatch, made
):
    root, _ = _job(tmp_path, monkeypatch)  # eight rows, a NN, a NT, a TN, a TT, then b's
    _thaw(root)
    record = _record(root, "b", "NN")  # of the fifth row
    start, linked, found = coverage._Window.start, [], {}

    def started(self):
        start(self)
        if self.pool is not None and not linked:
            # The check processes run, and the record becomes a link to the pipe on which
            # this process waits for the first of them to end. Reading it would wait too.
            linked.append(next(iter(self.started.values())).sentinel)
            record.unlink()
            record.symlink_to(f"/proc/self/fd/{linked[0]}")

    def refused(workers):  # the job holds a link that names nothing, so only the freeze reads it
        result, sha256 = _sealed(root)
        with _stating(workers), pytest.raises(freeze.FreezeError) as error:
            freeze.freeze(root, result, sha256)
        assert not any((root / name).exists() for name in FILES)
        return str(error.value)

    def frozen():
        found["refusal"] = refused(3)

    monkeypatch.setattr(coverage._Window, "start", started)
    with _threads(frozen) as (thread,):
        thread.start()
        thread.join(WAIT)
        assert not thread.is_alive(), "the freeze waits for its own check process"
    monkeypatch.setattr(coverage._Window, "start", start)
    # The four rows before it were parsed by check processes. The row itself was read in
    # its turn, when no check process was left, and its record names no open file.
    assert linked and made == [True] * 4
    try:
        left = stat.S_ISFIFO(os.fstat(linked[0]).st_mode)
    except OSError:
        left = False
    assert not left  # the pipe is not left open
    # Without check processes the record names a descriptor that never is one, and the
    # refusal is the same.
    record.unlink()
    record.symlink_to("/proc/self/fd/999999999")
    serial = refused(None)
    assert serial.startswith("b NN: unreadable record, audit or logic file: [Errno 2]")
    assert found["refusal"] == serial


# --- a build -----------------------------------------------------------------------------------


@pooled
def test_a_build_under_the_command_line_parses_beside_its_freeze_and_gives_the_same_job(
    tmp_path, monkeypatch, machine, grants
):
    gated = []
    harness.install(monkeypatch, LABELS)
    harness.steer(monkeypatch, 0, {"b NT": "raise"})
    gate = coverage.report

    def report(*arguments, **options):
        gated.append((sorted(options), coverage.stated()))
        return gate(*arguments, **options)

    def build(name, workers=3):
        return harness.build(tmp_path / name / "job", workers)

    monkeypatch.setattr(coverage, "report", report)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    # In a build that is not the command line's (as an MCP server's), nothing is stated.
    with _no_pool(monkeypatch):
        serial = build("serial")
    assert grants == [] and gated[-1][1] is False
    with coverage.beside():
        pooled = build("pooled")
    assert harness.comparable(pooled) == harness.comparable(serial)
    assert pooled["freeze"]["libraries"] == 7 and pooled["timing"]["freeze_check"] == "verified"
    # The freeze claimed the build's slots, within the build's three workers, and gave
    # them back.
    assert grants == [[3, 3, 3, 0]]
    stage = {entry["stage"]: entry for entry in pooled["timing"]["stages"]}["freeze"]
    assert stage["processes_started"] in (None, 1, 2, 3) and stage["workers"] == 1
    before = {entry["stage"]: entry for entry in serial["timing"]["stages"]}["freeze"]
    assert before["processes_started"] in (None, 0)
    # The harness's gate reads no file. Check processes were stated around it, it is given no
    # worker count, and nothing stays stated after the build.
    options, was_stated = gated[-1]
    assert was_stated and "workers" not in options and not coverage.stated()
    # A build with one worker states none.
    with coverage.beside(), _no_pool(monkeypatch):
        single = build("single", 1)
    assert gated[-1][1] is False and single["freeze"]["status"] == "frozen"
    assert grants == [[3, 3, 3, 0]]


def test_a_withdrawn_job_is_the_same(tmp_path, monkeypatch, grants):
    failures = {"a TN": "die"}  # a worker without an audit withdraws every library
    serial = _job(tmp_path, monkeypatch, failures=failures, name="serial")[1]
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    with coverage.beside():
        root, pooled = _job(tmp_path, monkeypatch, failures=failures, name="pooled")
    assert harness.comparable(pooled) == harness.comparable(serial)
    assert all(row["logic_file"] is None for row in pooled["libraries"])
    assert pooled["verdict"] == {"status": "failed", "reasons": ["no logic file was written"]}
    assert "freeze" not in pooled and not any((root / name).exists() for name in FILES)
    assert grants == []  # no published library, so nothing to parse


@pooled
def test_a_build_with_a_refused_freeze_is_the_same(tmp_path, monkeypatch, machine, grants):
    # Fake library workers and real check processes. The second library's record disagrees.
    fakes.install(monkeypatch, ("a", "b"), overrides={("a", "NT"): {"kernel_count": 3}}, arch=ARCH)
    serial = harness.build(tmp_path / "serial" / "job", 3)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    with coverage.beside():
        pooled = harness.build(tmp_path / "pooled" / "job", 3)
    reason = "a NT: the kernel counts of the row, the worker record and its kernel list differ"
    assert pooled["freeze"] == serial["freeze"] == {"status": "refused", "reason": reason}
    failed = {"status": "failed", "reasons": [f"freeze: {reason}"]}
    assert pooled["verdict"] == serial["verdict"] == failed
    assert grants == [[3, 3, 3, 0]]  # claimed by the freeze, and given back by its refusal
    root = Path(pooled["out_dir"])
    assert not any((root / name).exists() for name in FILES)
    # The job as it is saved is the one of a build without check processes (what differs
    # between two runs of one request is masked, as the harness does).
    saved = [
        harness._masked(
            fakes.load(Path(job["out_dir"]) / freeze.JOB),
            str(job["out_dir"]),
            (freeze.JOB,),
            harness.VOLATILE,
        )
        for job in (pooled, serial)
    ]
    assert saved[0] == saved[1] and saved[0]["freeze"] == pooled["freeze"]


@pooled
def test_the_command_line_states_check_processes_and_an_mcp_server_does_not(
    tmp_path, monkeypatch, machine, grants, pools
):
    fakes.install(monkeypatch, arch=ARCH)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    # On the command line the build's freeze has the four libraries parsed by check processes.
    out = tmp_path / "cli" / "job"
    assert driver.main(["--arch", ARCH, "--out", str(out)]) == 0
    assert pools == [4] and grants == [[4, 4, 4, 0]]
    assert freeze.verify(out)["status"] == "verified" and not coverage.stated()
    # Its session audit holds every check process, each with all it opened.
    audit = json.loads((out / "library-free-audit.json").read_text())
    assert audit["clean"] is True and 1 <= len(audit["child_processes"]) <= 4
    assert all(child["complete"] for child in audit["child_processes"])
    # In an MCP server the same build makes no check process and claims nothing for one.
    status = {"status": "ok", "traced": False, "pid": None, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: status)
    work = tmp_path / "mcp"
    work.mkdir()
    request = {"description": f"an Origami library of every data type for {ARCH}"}
    with _no_pool(monkeypatch), fakes.session(work):
        job = fakes.server(work).handlers.call(
            "kintsugi_build_library", dict(request, wait_seconds=60)
        )
    assert job["result"]["freeze"]["status"] == "frozen"
    assert pools == [4] and grants == [[4, 4, 4, 0]]
    served = Path(job["result"]["out_dir"])
    # The two freezes list the same four libraries with the same bytes.
    listed = [(path / freeze.LIST).read_text().splitlines() for path in (out, served)]
    assert listed[0] == listed[1] and len(listed[0]) == 4


# --- the gate ----------------------------------------------------------------------------------

LOGIC = {
    "nn.yaml": "DefaultSolution: {MXScaleFormat: NoSwizzle}\nSolutions:\n- {Name: one}\n- {Name: two}\n",
    "nt.yaml": "Solutions:\n- {Name: one, MXScaleFormat: HostPreSwizzle}\n",  # another layout
    "tn.yaml": "Solutions: [1, 2\n",  # not YAML
    "tt.yaml": "Solutions:\r\n- {Name: café, MXScaleFormat: InMemorySwizzle}\r\n",
    "empty.yaml": "Solutions: []\n",
    # Two layouts in one value, as a set, so their order in the refusal is the parser's.
    "set.yaml": "Solutions:\n- {MXScaleFormat: !!set {3: null, 11: null}}\n",
    "bom.yaml": "\ufeffSolutions:\n- {MXScaleFormat: NoSwizzle}\n",
}


def _case(layout, store="column"):
    return mx.Case(MX_LABEL, layout, MX_MODE, MX_MODE, store, "column")


def _mx_row(case):
    passed = {"status": "pass", "reason": ""}
    return {"case": mx.case_id(case), "status": "served", "stage": None, "stages": {"api": passed}}


def _catalog(monkeypatch):
    """The catalog without the generator, with one type and one scale mode that needs the
    natural scale layouts."""
    monkeypatch.setattr(coverage, "candidates", lambda: {MX_LABEL: {"key": ["F8", "F8", "B", "S"]}})
    monkeypatch.setattr(mx, "modes", lambda: {MX_MODE: {"need": "Natural"}})


def _halves(paths, case, workers):
    """``mx.solutions_problem`` of each path as the gate of a command-line build makes it
    while check processes run, read ahead by ``mx._solutions_read`` and judged in turn by
    ``mx._solutions_judged``."""

    def reading():
        with coverage.window(mx.solution_formats, len(paths)) as ahead:
            for path in paths:
                read = mx._solutions_read(path, case)
                data = read[2].data
                ahead.reading(len(data or b""))
                ahead.add(read, data)
                while ahead.full():
                    yield ahead.next()
            while ahead:
                yield ahead.next()

    with _stating(workers), contextlib.closing(reading()) as turns:
        return [mx._solutions_judged(read, parse_made) for read, parse_made in turns]


@pooled
def test_the_solutions_of_an_mx_library_are_judged_the_same(tmp_path, monkeypatch, made):
    _catalog(monkeypatch)
    files = [tmp_path / name for name in LOGIC]
    for path in files:
        path.write_text(LOGIC[path.name], newline="")
    binary = tmp_path / "binary.yaml"
    binary.write_bytes(b"Solutions: \xff\xfe\n")  # no text
    paths, case = [*files, binary, tmp_path / "none.yaml"], _case("NN")
    with _no_pool(monkeypatch):
        serial = [mx.solutions_problem(path, case) for path in paths]
        assert _halves(paths, case, None) == serial
    assert serial[0] is None and serial[3] is None and serial[6] is None
    assert serial[1].startswith("solutions declare MXScaleFormat ['HostPreSwizzle']")
    # The words of an unreadable file name it, as the parse of its handle does.
    assert serial[2].startswith("unreadable solutions: ") and str(files[2])[:40] in serial[2]
    assert serial[4].startswith("solutions declare MXScaleFormat nothing")
    assert serial[5].startswith("solutions declare MXScaleFormat ['{") and "11" in serial[5]
    assert serial[7].startswith("unreadable solutions: 'utf-8' codec")
    assert serial[8].startswith("unreadable solutions: [Errno 2]")
    for workers in (2, 6):
        assert _halves(paths, case, workers) == serial, workers
    # The readable files with plain solutions were parsed by a check process. The ones that
    # are no YAML or no text are parsed again here, for their words; the set is this
    # process's own; the file that could not be opened was handed to no process.
    assert made == [False] * 9 + [True, True, False, True, True, False, True, False, False] * 2


class _Unread:
    """The ``os`` module of ``mx`` with a ``read`` that fails."""

    def __getattr__(self, name):
        return getattr(os, name)

    @staticmethod
    def read(descriptor, size):
        raise OSError(5, "Input/output error")


def test_only_a_regular_file_read_to_its_end_is_read_ahead(tmp_path, monkeypatch):
    _catalog(monkeypatch)
    case, good = _case("NN"), tmp_path / "good.yaml"
    good.write_text(LOGIC["nn.yaml"])
    # A regular file is read once, to its end, under the name ``open`` gives its file.
    kept = mx._solutions_read(good, case)[2]
    with open(good) as handle:
        assert (kept.name, kept.data, kept.error) == (handle.name, good.read_bytes(), None)
    # One that cannot be opened keeps the error ``open`` has for it, for its turn.
    missing = tmp_path / "none.yaml"
    kept = mx._solutions_read(missing, case)[2]
    with pytest.raises(FileNotFoundError) as plain:
        open(missing)
    assert kept.data is None and type(kept.error) is FileNotFoundError
    assert str(kept.error) == str(plain.value)
    # A pipe nobody writes to, a link to it and a directory are not read, and none is waited
    # for. A name that is no text is not asked.
    pipe, link = tmp_path / "pipe", tmp_path / "link.yaml"
    os.mkfifo(pipe)
    link.symlink_to(pipe)
    for other in (pipe, link, tmp_path):
        assert not mx._regular(str(other))
        with pytest.raises(mx._Other):
            mx._solutions_read(other, case)
        with pytest.raises(freeze._Other):
            freeze._bytes_of(other)
    assert mx._regular(str(good)) and not mx._regular(str(missing)) and not mx._regular(good)
    # With a read that fails, the file is not read ahead.
    with monkeypatch.context() as patched:
        patched.setattr(mx, "os", _Unread())
        with pytest.raises(mx._Other):
            mx._solutions_read(good, case)
    # The freeze's rows give the bytes, and the errors, of ``read_bytes``.
    large = tmp_path / "large.json"
    large.write_bytes(b"0123456789" * 30000)
    for path in (good, large):
        assert freeze._bytes_of(path) == path.read_bytes()
    with pytest.raises(FileNotFoundError) as plain:
        missing.read_bytes()
    with pytest.raises(FileNotFoundError) as ahead:
        freeze._bytes_of(missing)
    assert str(ahead.value) == str(plain.value)


def _given(path, case, monkeypatch):
    """The stream ``mx._solutions_judged`` gives the parser for a file read ahead."""
    given = []
    with monkeypatch.context() as patched:
        patched.setattr(yaml, "safe_load", lambda stream: given.append(stream) or {})
        mx._solutions_judged(mx._solutions_read(path, case))
    return given[0]


def test_the_parser_is_given_what_was_read_as_the_open_file_gives_it(tmp_path, monkeypatch):
    _catalog(monkeypatch)
    contents = (
        b"a\r\nb\rc\n",
        "\ufeffbom: 1\n".encode(),
        b"x" * 20000,
        "caf\u00e9 ".encode() * 5000,
        b"x" * 8191 + "\u00e9".encode() + b"y" * 9000,  # a character across two reads
        b"",
        b"\xff\xfe",  # no text
        b"x" * 9000 + b"\xff",  # no text, in the second read
    )
    for data in contents:
        path = tmp_path / "text.yaml"
        path.write_bytes(data)
        again = _given(path, _case("NN"), monkeypatch)
        with open(path) as handle:
            # A text stream of the interpreter's own, as the open file is, under its name.
            assert type(again) is type(handle) and again.name == handle.name
            facts = ("encoding", "errors", "line_buffering", "newlines")
            assert [getattr(again, fact) for fact in facts] == [
                getattr(handle, fact) for fact in facts
            ]
            assert again.seekable() and handle.seekable()
            # Asked as the parser asks, it gives the same text, or fails with the same words.
            for _ in range(len(data) // 4096 + 3):
                pieces = []
                for stream in (handle, again):
                    try:
                        pieces.append(stream.read(4096))
                    except ValueError as error:
                        pieces.append((type(error), str(error)))
                assert pieces[0] == pieces[1]


def _at(limit, check):
    """What ``check()`` gives with ``limit`` frames of recursion left below this one."""
    before = sys.getrecursionlimit()
    sys.setrecursionlimit(coverage._depth() + limit)
    try:
        return check()
    except RecursionError as error:
        return f"raised: {error}"
    finally:
        sys.setrecursionlimit(before)


def _from_text(text):
    """``mx.solutions_problem``'s parse, of a text stream that decodes nothing."""
    try:
        yaml.safe_load(io.StringIO(text))
    except Exception as error:  # noqa: BLE001 - as ``mx.solutions_problem`` words it
        return f"unreadable solutions: {error}"[:200]
    return None


def test_a_file_read_ahead_is_parsed_in_place_as_deep_as_the_open_file(tmp_path, monkeypatch):
    _catalog(monkeypatch)
    case, path = _case("NN"), tmp_path / "nested.yaml"
    # Solutions the case can use, and a field nothing reads. It holds forty sequences in each
    # other around text that the parser is still reading, that deep, when the open file decodes
    # its second 8192 bytes.
    text = LOGIC["nn.yaml"] + "Ignored:\n" + "- " * 40 + '"' + "a" * 12000 + '"\n'
    path.write_text(text)
    read = mx._solutions_read(path, case)
    assert mx.solutions_problem(path, case) is None and mx._solutions_judged(read) is None
    limits = range(20, 200)
    plain = [_at(limit, lambda: mx.solutions_problem(path, case)) for limit in limits]
    ahead = [_at(limit, lambda: mx._solutions_judged(read)) for limit in limits]
    # At every depth the file read ahead is parsed, or refused, as the open file is.
    assert ahead == plain
    assert plain[-1] is None and "recursion" in plain[0] and {None} < set(plain)
    # The depth at which the open file is first parsed is one a text stream that decodes
    # nothing does not need, so the comparison is of the decoding too.
    texts = [_at(limit, lambda: _from_text(text)) for limit in limits]
    assert texts.index(None) < plain.index(None)


def _gate_job(tmp_path, monkeypatch):
    """Returns ``(root, found, libraries, names)``, which are a job directory with MX logic
    files, the cases the catalog serves, the job's library rows and the names of the cases."""
    _catalog(monkeypatch)
    root = (tmp_path / "job").resolve()
    root.mkdir()
    served = [_case(layout) for layout in LAYOUTS] + [_case("TN", "swizzled")]
    served += [_case("TT", "swizzled")]
    found = {MX_LABEL: ([_mx_row(case) for case in served], {})}

    def header(arch, label, layout, path, out_dir, attached=None, requested=()):
        # Stands in for the header check, which needs the generator. The file must be in
        # the job. The solutions are read and judged by the gate's own code.
        if not Path(path).resolve().is_relative_to(out_dir):
            return f"logic file outside the job's directory: {Path(path).name}"
        return None

    monkeypatch.setattr(coverage, "artifact_problem", header)
    monkeypatch.setattr(mx, "form_label", lambda case: case.label)

    def library(case, name, outcome="built", directory=root):
        (directory / name).write_text(LOGIC[name], newline="")
        row = dict(type=MX_LABEL, layout=case.layout, mx=mx.case_id(case), outcome=outcome)
        return dict(row, logic_file=str(directory / name))

    libraries = [
        library(served[0], "nn.yaml"),
        library(served[1], "nt.yaml"),  # solutions of another scale layout
        library(served[2], "tn.yaml"),  # not YAML
        library(served[3], "tt.yaml", outcome="failed"),  # not built, so not judged
        library(served[4], "empty.yaml"),
        library(served[5], "bom.yaml", directory=tmp_path),  # outside the job, so not read
        dict(library(served[0], "set.yaml"), mx="no case of the job"),  # not read either
    ]
    return root, found, libraries, [mx.case_id(case) for case in served]


def test_the_mx_gate_without_check_processes_reads_as_it_always_did(tmp_path, monkeypatch):
    root, found, libraries, _ = _gate_job(tmp_path, monkeypatch)
    plain = coverage.report(ARCH, [], libraries, out_dir=root, mx_rows=found)
    # Stated, but no check process is started (this Python is too old for one; one
    # process; rows that cannot be counted). No file is read ahead of its library's turn
    # or further than the parser asks, and the gate is the plain one.
    monkeypatch.setattr(mx, "_solutions_read", lambda *_: pytest.fail("a file was read ahead"))
    section = mx.section(ARCH, found, libraries, None, root)
    with _no_pool(monkeypatch):
        with _stating(1):
            assert coverage.report(ARCH, [], libraries, out_dir=root, mx_rows=found) == plain
        with _stating(4):
            assert mx.section(ARCH, found, collections.deque(libraries), None, root) == section
            monkeypatch.setattr(coverage, "POOLED_PYTHON", (99, 0))
            assert coverage.report(ARCH, [], libraries, out_dir=root, mx_rows=found) == plain


@pooled
def test_the_mx_gate_is_the_same_with_its_parses_made_beside_it(tmp_path, monkeypatch, made):
    root, found, libraries, names = _gate_job(tmp_path, monkeypatch)

    def gate(workers):
        with fakes.session(tmp_path) as active, _stating(workers):
            report = coverage.report(ARCH, [], libraries, out_dir=root, mx_rows=found)
        assert not active.violations
        opened = {name: active.accessed.get(str(root / name)) for name in LOGIC}
        return report, _saved(report), opened

    with _no_pool(monkeypatch):
        serial = gate(None)
        assert mx.section(ARCH, found, libraries, None, root)["uncovered"] == (
            serial[0]["mx"]["uncovered"]
        )
    assert serial[0]["mx"]["covered"] == [names[0]]
    assert [item["case"] for item in serial[0]["mx"]["uncovered"]] == names[1:]
    assert serial[0]["mx"]["uncovered"][1]["problem"].startswith("unreadable solutions: ")
    assert serial[0]["mx"]["uncovered"][4]["problem"].startswith("logic file outside")
    # The gate opens the four built libraries of the job's cases once each, and no other.
    assert serial[2] == {
        **dict.fromkeys(LOGIC),
        **dict.fromkeys(list(LOGIC)[:3], 1),
        "empty.yaml": 1,
    }
    for workers in (2, 6):
        assert gate(workers) == serial, workers
    # The three built files that are YAML were parsed by check processes, the one that
    # is not was parsed again by the gate, for its words; the others were not read.
    assert made == [True, True, False, True, False, False] * 2


@pooled
@needs_generator
def test_the_gate_with_the_generator_s_header_check_is_the_same(tmp_path, monkeypatch, made):
    from . import test_mx as real  # its logic files of real MX cases; read only

    root = (tmp_path / "job").resolve()
    one = real.case(real.F8, "TN", real.PRE, real.PRE)
    packed = real.case(real.F8, "TN", real.PACKED, real.PACKED)
    swizzled = real.case(real.F8, "TN", real.PRE, real.PRE, "swizzled")
    unscaled = real.case(real.FP4, "TN", None, None, "swizzled", "swizzled")
    files = {
        one: real.write_mx(root, ARCH, one),
        packed: real.write_mx(root, ARCH, packed),  # solutions of a layout it cannot use
        swizzled: real.write_mx(root, ARCH, swizzled, MXBlockA=16),  # another header
        unscaled: real.write_mx(root, ARCH, unscaled, solutions=(None,)),
    }
    found = {
        real.F8: ([real.mx_row(case) for case in (one, packed, swizzled)], {}),
        real.FP4: ([real.mx_row(unscaled)], {}),
    }
    libraries = [
        dict(type=case.label, layout=case.layout, mx=mx.case_id(case), outcome="built")
        | dict(logic_file=path)
        for case, path in files.items()
    ]

    def gate(workers):
        with fakes.session(tmp_path) as active, _stating(workers):
            section = mx.section(ARCH, found, libraries, None, root)
        assert not active.violations
        opened = {path: active.accessed.get(path) for path in files.values()}
        return section, _saved(section), opened

    with _no_pool(monkeypatch):
        serial = gate(None)
    assert mx.case_id(one) in serial[0]["covered"]
    problems = {item["case"]: item["problem"] for item in serial[0]["uncovered"]}
    assert "MXScaleFormat ['HostPreSwizzle']" in problems[mx.case_id(packed)]
    assert "MXBlockA" in problems[mx.case_id(swizzled)]
    assert gate(2) == serial and gate(3) == serial
    # The libraries whose header TensileLite accepts and whose solutions are checked had
    # them parsed by a check process; the others were not read further, as without them.
    assert made == [True, True, False, False] * 2
    # A library given solutions of another layout after it was built is refused the same.
    Path(files[one]).write_text(real.logic_text(ARCH, one, ("0u0", "0u1"), ("NoSwizzle",)))
    with _no_pool(monkeypatch):
        tampered = gate(None)
    assert mx.case_id(one) not in tampered[0]["covered"] and gate(3) == tampered


@pooled
def test_a_parse_made_beside_the_loop_is_the_parse_in_every_value(tmp_path, monkeypatch, made):
    root, result = _job(tmp_path, monkeypatch)
    logic = [Path(row["logic_file"]) for row in result["libraries"] if row["logic_file"]]
    assert len(logic) >= 8
    # The solution UIDs of every logic file of a job, parsed here and by a check process.
    here = [freeze._solutions_in(path.read_bytes()) for path in logic]
    with _stating(4):
        assert _loop(logic, parse=freeze._solutions_in) == here
    assert made == [True] * len(logic)
    # The scale layouts of solutions that share a value, hold every plain kind of value,
    # a byte order mark and both kinds of line end, as the gate reads them from the bytes.
    texts = [
        "DefaultSolution: {MXScaleFormat: &one [1, 2.5, 0x1F, 1.0e+3, .inf, ~, true]}\n"
        "Solutions:\n- {}\n- {MXScaleFormat: *one}\n- {MXScaleFormat: {text: [a, 'b']}}\n",
        "\ufeffSolutions:\r\n- {MXScaleFormat: café}\r\n- {MXScaleFormat: 12345678901234567890}\r\n",
        "Solutions:\n- {MXScaleFormat: !!binary aGVsbG8=}\n- {MXScaleFormat: 2026-12-25 12:00:00+01:00}\n",
    ]

    def reading():
        with coverage.window(mx.solution_formats, len(texts)) as ahead:
            for text in texts:
                ahead.reading(len(text))
                ahead.add(text, text.encode())
                while ahead.full():
                    yield ahead.next()
            while ahead:
                yield ahead.next()

    del made[:]
    with _stating(3), contextlib.closing(reading()) as turns:
        beside = [(text, parse_made) for text, parse_made in turns]
    # The third holds bytes, which are plain, and a date, which is not, so it is parsed here.
    assert made == [True, True, False]
    for text, parse_made in beside[:2]:
        formats = mx.solution_formats(text.encode())
        assert parse_made[0] == formats and _typed(parse_made[0]) == _typed(formats)
    shared = beside[0][1][0]
    assert shared[0] is shared[1] and shared[0] == [1, 2.5, 31, 1000.0, float("inf"), None, True]


def _typed(value):
    """``value`` with the type of every part of it, so that equal values of other types differ."""
    if isinstance(value, dict):
        return [(_typed(key), _typed(item)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return type(value).__name__, [_typed(item) for item in value]
    return type(value).__name__, repr(value)
