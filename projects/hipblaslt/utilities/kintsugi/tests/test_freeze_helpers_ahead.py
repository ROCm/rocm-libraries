# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The freeze of a job whose libraries were built with helpers is read ahead like any other.
The audits of a library's helpers are read with the library's own files, where the plain loop
reads them, while check processes parse the logic files; what the audits say is taken in the
library's turn. The files are the ones the plain loop opens, once and in its order; a refusal
is the plain loop's, at the same library; the freeze is the same bytes.

Real files (the libraries of the fake workers, each with the audits of its helpers beside its
worker's) and real spawned check processes, stated as ``test_job_checks`` states them. No
generator, scorer or GPU.
"""

import collections
import contextlib
import datetime
import errno
import functools
import hashlib
import io
import json
import multiprocessing
import os
import stat
import sys
import tempfile
import types
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, freeze, guard, helpers, provenance

from . import job_check_cases as cases
from . import parallel_harness as harness
from . import zeroshot_fakes as fakes
from .test_job_checks import FILES, WAIT, _notes, _state, _stating, _thaw, _threads, _until, pooled

ARCH = harness.ARCH
LAYOUTS = ("NN", "NT", "TN", "TT")
MANY = tuple("abcdefghijkl")  # 48 libraries
MX_LABEL = "f8->b8/f32"
MX_MODE = "BLOCK"
PID = 4200  # the helpers of a library are the processes PID + 1, PID + 2, ...
UNACCOUNTED = "a helper's file-read audit is missing or not clean"
# Where the kernel tells the system call a thread of this process is blocked in. The file
# holds the call's number, then its arguments in hexadecimal ("running" for a thread that is
# not blocked).
SYSCALL = "/proc/self/task/{}/syscall"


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
    """Every test ends without a live check process and with nothing stated on its thread."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    yield
    assert multiprocessing.active_children() == []
    assert not coverage.stated()
    assert not getattr(coverage._STATED, "beside", False)
    assert not getattr(coverage._STATED, "running", False)


@pytest.fixture
def taken(monkeypatch):
    """For each row judged by a freeze that had check processes stated, whether a check process
    parsed its logic file. In the rows' order."""
    found, real = [], coverage._Window.made

    def watched(self, future):
        answer = real(self, future)
        found.append(bool(answer))
        return answer

    monkeypatch.setattr(coverage._Window, "made", watched)
    return found


def _name(row):
    return row.get("mx") or f"{row.get('type')} {row.get('layout')}"


def _helped(root, record, count):
    """Make ``record``, as a fake worker returned it, the record of a library built with
    ``count`` helpers. It lists them, the audit of each is beside the worker's, and the
    worker reports having written them. Returns the helpers' audit files, in their order."""
    audit, found = Path(record["file_read_audit"]["file"]), []
    for index in range(1, count + 1):
        found.append(helpers.audit_path(audit, index))
        found[-1].write_text(json.dumps({"clean": True, "violations": [], "pid": PID + index}))
    record["file_read_audit"].update(
        helpers_expected=count,
        helpers=[
            {"helper": index, "exit": 0, "pid": PID + index, "audit": {"file": str(path)}}
            for index, path in enumerate(found, 1)
        ],
        helpers_failed=None,
    )
    stored = next(root / name for name in record["written"] if Path(name).match("record_*.json"))
    stored.write_text(json.dumps({key: record[key] for key in record if key != "written"}))
    for path in (stored, *found):
        record["written"][path.relative_to(root).as_posix()] = provenance.sha256_file(path)
    return found


def _job(tmp_path, labels=("a", "b"), helped=2, mx=False):
    """A job of the fake workers' libraries, the four layouts of each label, with its job record.

    With ``mx`` the job also has two MX libraries of the first label. Returns ``root``,
    ``result``, ``sha256``, the ``names`` of its rows in their order and, for each, the
    ``files`` its turn reads, in the order the plain loop reads them. Those are its logic
    file, the worker's record and audit, and the audits of its helpers. ``helped`` is how many
    helpers each library was built with, or ``{row: how many}`` for the rows that had any.
    """
    root = (tmp_path / "job").resolve()
    work = fakes.worker()
    records = [work(ARCH, label, layout, root, [], {}) for label in labels for layout in LAYOUTS]
    if mx:
        case = f"{labels[0]} {{}} {MX_MODE}+{MX_MODE} column/column"
        plans = [{"case": case.format(layout), "base": False} for layout in ("TN", "TT")]
        records += [
            work(ARCH, labels[0], plan["case"].split(" ")[1], root, [], {"mx": plan})
            for plan in plans
        ]
    rows, files = [], {}
    for record in records:
        row = driver._summary(record)
        count = helped.get(_name(row), 0) if isinstance(helped, dict) else helped
        audits = _helped(root, record, count) if count else []
        rows.append(row)
        own = [Path(record["logic_file"])]
        own += [root / name for name in record["written"] if Path(name).match("record_*.json")]
        own.append(Path(record["file_read_audit"]["file"]))
        files[_name(row)] = [path.relative_to(root).as_posix() for path in (*own, *audits)]
    result = {
        "arch": ARCH,
        "libraries": [row for row in rows if not row["mx"]],
        "mx_libraries": [row for row in rows if row["mx"]],
        "written": {name: sha for record in records for name, sha in record["written"].items()},
        "coverage": {"passes": True, "reasons": []},
    }
    data = (json.dumps(result, indent=1) + "\n").encode()
    (root / freeze.JOB).write_bytes(data)
    return types.SimpleNamespace(
        root=root,
        result=result,
        sha256=hashlib.sha256(data).hexdigest(),
        names=[_name(row) for row in rows],
        files=files,
    )


def _frozen(job, workers):
    """``(outcome, freeze files, modes)`` of freezing the job with the check processes
    ``workers`` states. With None nothing is stated."""
    with _stating(workers):
        return freeze.freeze(job.root, job.result, job.sha256), *_state(job.root)


def _refused(job, workers):
    """Why the job's freeze is refused; nothing may be written or made read-only."""
    before = _state(job.root)
    with _stating(workers), pytest.raises(freeze.FreezeError) as refused:
        freeze.freeze(job.root, job.result, job.sha256)
    assert _state(job.root) == before and not before[0]
    return str(refused.value)


class _Watch(guard.LibraryFree):
    """A session guard over a test's directory that also keeps what this process does with
    a job, as it happens.

    ``seen`` holds ``("open", name)`` for every open of a file of the job, by its name there,
    and ``("judged", row)`` when a row is reconciled. ``alive`` holds, for each row that is
    reconciled, how many check processes are alive then.
    """

    def __init__(self, work_dir, root):
        super().__init__(denied_roots=[str(work_dir / "denied")], allowed_roots=[str(work_dir)])
        self.inside, self.seen, self.alive = str(root) + os.sep, [], []

    def _hook(self, event, args):
        path = guard._path(args[0]) if event == "open" and args else None
        if path is not None and os.path.abspath(path).startswith(self.inside):
            self.seen.append(("open", os.path.abspath(path)[len(self.inside) :]))
        super()._hook(event, args)


@contextlib.contextmanager
def _watched(tmp_path, job, monkeypatch, before=None):
    """Within the block this process is watched (``_Watch``). ``before`` is ``{row: call}``,
    what the test does when that row's turn has come, before it is reconciled."""
    active, real = _Watch(tmp_path, job.root), freeze._reconcile

    def reconcile(root, row, read=None, made=()):
        active.seen.append(("judged", _name(row)))
        active.alive.append(len(multiprocessing.active_children()))
        (before or {}).get(_name(row), bool)()
        return real(root, row, read, made)

    with monkeypatch.context() as patched, active:
        patched.setattr(freeze, "_reconcile", reconcile)
        yield active


def _opens(active):
    return [name for what, name in active.seen if what == "open"]


def _judged(active):
    return [name for what, name in active.seen if what == "judged"]


def _turns(job, names, count):
    """What a loop that reads ``count`` rows ahead of the row it judges does with the rows
    ``names``. It opens the files of each as it is read and judges each row in its turn."""
    found, read = [], collections.deque()
    for name in names:
        found += [("open", path) for path in job.files[name]]
        read.append(name)
        if len(read) == count:
            found.append(("judged", read.popleft()))
    return found + [("judged", name) for name in read]


def _stopped(job, names, row, count, read):
    """What such a loop does where the reading ahead ends at ``row``, the row after
    ``names``, of whose files it read the first ``read``. The rows before it are judged,
    then the row, and the rest of its files is opened in its turn."""
    found = _turns(job, names, count)
    left = min(len(names), count - 1)  # judged only once the reading has ended
    mine = [("open", path) for path in job.files[row]]
    return found[: len(found) - left] + mine[:read] + found[len(found) - left :] + [("judged", row)]


def _parses(notes):
    """``{process: how many logic files it parsed}`` since this was last asked."""
    found = {int(note.name): note.stat().st_size for note in notes.iterdir()}
    for note in notes.iterdir():
        note.unlink()
    return found


def _noting(tmp_path, monkeypatch):
    """Have every parse of a logic file noted by the process that makes it. Returns the
    directory of the notes."""
    notes = _notes(tmp_path)
    monkeypatch.setattr(freeze, "_solutions_in", cases.solutions)
    cases.steer(monkeypatch, {"notes": str(notes)})
    return notes


def _of_job(active, job):
    """``{path: how often}`` of everything in the job's directory that a session's audit
    holds. That is what this process opened or listed there, and what a check process did."""
    inside = str(job.root)
    return {path: count for path, count in active.accessed.items() if guard._inside(path, inside)}


def _opening(thread, flags):
    """Whether ``thread`` is blocked in a system call that opens a file with ``flags``, as
    the kernel tells it (``SYSCALL``). The arguments of such a call are the directory the
    name is relative to, the name and the flags."""
    told = Path(SYSCALL.format(thread.native_id)).read_text().split()
    return len(told) > 3 and int(told[3], 16) == flags


# --- parsed beside the loop ----------------------------------------------------------------


@pooled
def test_the_logic_files_of_a_job_built_with_helpers_are_parsed_by_check_processes(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path, MANY)  # every library was built with two helpers
    count, notes = len(job.names), _noting(tmp_path, monkeypatch)
    with fakes.session(tmp_path) as alone:
        plain = _frozen(job, None)
    assert plain[0]["status"] == "frozen" and plain[0]["libraries"] == count == 48
    assert _parses(notes) == {os.getpid(): count}
    sealed = json.loads(plain[1][freeze.RECORD])["records"]
    assert sum(".helper-" in name for name in sealed) == 2 * count
    for workers in (2, 5):
        _thaw(job.root)
        with fakes.session(tmp_path) as active:
            assert _frozen(job, workers) == plain
        assert freeze.verify(job.root)["status"] == "verified"
        found = _parses(notes)
        here = found.pop(os.getpid(), 0)
        assert here == 0, f"{here} of {count} logic files were parsed in the freeze's own process"
        assert sum(found.values()) == count and 1 <= len(found) <= workers
        # Every check process reported all it opened, and none of them a file of the job.
        assert not active.violations
        assert active.children and all(child["complete"] for child in active.children.values())
        assert {active.accessed.get(str(job.root / name)) for name in sealed} == {2}
        logic = [job.files[name][0] for name in job.names]
        assert {active.accessed.get(str(job.root / name)) for name in logic} == {1}
        # The same holds for every file of the job, its record and the freeze's files too. The
        # session's audit holds each as often as that of the freeze without check processes.
        assert _of_job(active, job) == _of_job(alone, job) and _of_job(alone, job)
    assert taken == [True] * (2 * count)


@pooled
def test_a_freeze_of_base_and_mx_libraries_built_with_helpers_is_the_same_bytes(
    tmp_path, monkeypatch
):
    job = _job(tmp_path, (MX_LABEL,), mx=True)
    notes, states = _noting(tmp_path, monkeypatch), []
    for workers in (None, 1, 2, 6):
        states.append(_frozen(job, workers))
        assert freeze.verify(job.root)["status"] == "verified"
        found = _parses(notes)
        if workers in (None, 1):
            assert found == {os.getpid(): 6}
        else:
            assert os.getpid() not in found and sum(found.values()) == 6
        _thaw(job.root)
    assert states[0][0]["status"] == "frozen" and states[0][1].keys() == set(FILES)
    assert all(state == states[0] for state in states[1:])
    frozen = json.loads(states[0][1][freeze.RECORD])
    assert len(frozen["published"]) == 4 and len(frozen["mx_published"]) == 2
    assert [item["mx"] for item in frozen["mx_published"]] == job.names[4:]
    assert sum(".helper-" in name for name in frozen["records"]) == 12


@pooled
def test_a_build_with_helpers_under_the_command_line_has_its_freeze_parsed_beside(
    tmp_path, monkeypatch, taken
):
    pytest.importorskip("numpy")
    from .test_helpers import GUARDED
    from .test_helpers import _job as stubbed
    from .test_helpers import _saved

    fakes.machine(monkeypatch)
    stubbed(monkeypatch)  # the driver's real worker and real helper processes, a stub synthesis
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    # A build that is not the command line's states nothing, so its freeze is the plain loop.
    plain = driver.build_all(ARCH, tmp_path / "plain", workers=6, helpers=2, **GUARDED)
    assert plain["freeze"]["status"] == "frozen" and taken == []
    with coverage.beside():
        beside = driver.build_all(ARCH, tmp_path / "beside", workers=6, helpers=2, **GUARDED)
    # In the command line's build each of the four libraries lists the two helpers its worker
    # had, and the logic file of each was parsed by a check process.
    assert beside["freeze"]["status"] == "frozen" and taken == [True] * 4
    assert beside["verdict"] == plain["verdict"] and not coverage.stated()
    for name in ("plain", "beside"):
        sealed = json.loads((tmp_path / name / freeze.RECORD).read_text())["records"]
        assert sum(".helper-" in record for record in sealed) == 8
        assert freeze.verify(tmp_path / name)["status"] == "verified"
    assert _saved(tmp_path / "plain") == _saved(tmp_path / "beside")


# --- the files, in the plain loop's order --------------------------------------------------


@pooled
def test_the_files_are_opened_once_and_in_the_plain_loop_s_order_while_read_ahead(
    tmp_path, monkeypatch, taken
):
    helped = {"a NT": 1, "a TN": 2, "b NN": 1, "b TT": 3}  # and four rows without helpers
    job = _job(tmp_path, helped=helped)
    names = job.names
    assert names == [f"{label} {layout}" for label in ("a", "b") for layout in LAYOUTS]
    # ``_reconcile`` alone, row by row, opens a row's logic file, the worker's record and audit,
    # then the audit of each of its helpers.
    with _watched(tmp_path, job, monkeypatch) as alone:
        entries = [freeze._reconcile(job.root, row) for row in job.result["libraries"]]
    order = _opens(alone)
    assert order == [path for name in names for path in job.files[name]]
    assert len(order) == len(set(order)) == 8 * 3 + 7
    with _watched(tmp_path, job, monkeypatch) as plain:
        frozen = _frozen(job, None)
    assert _opens(plain)[: len(order)] == order
    assert json.loads(frozen[1][freeze.RECORD])["published"] == entries
    _thaw(job.root)
    with _watched(tmp_path, job, monkeypatch) as ahead:
        assert _frozen(job, 3) == frozen
    # With three check processes this process opens the same files as often and in the same
    # order, the helpers' audits where the plain loop opens them.
    assert _opens(ahead) == _opens(plain)
    assert not ahead.violations
    assert [ahead.accessed.get(str(job.root / name)) for name in order] == [
        plain.accessed.get(str(job.root / name)) for name in order
    ]
    assert not [path for path in ahead.accessed if path.startswith("/proc/self/fd")]
    assert ahead.children and all(child["complete"] for child in ahead.children.values())
    # It does so while it reads three rows ahead of the row it judges, past the rows with
    # helpers, and every logic file is parsed by a check process.
    loop = len(order) + len(names)
    assert ahead.seen[:loop] == _turns(job, names, 3)
    assert taken == [True] * 8


@pooled
def test_a_refused_freeze_of_a_job_built_with_helpers_has_read_at_most_a_row_per_process_ahead(
    tmp_path, monkeypatch
):
    job = _job(tmp_path)  # eight rows, two helpers each
    names = job.names
    stored = job.root / job.files["a NT"][1]
    record = json.loads(stored.read_text())
    stored.write_text(json.dumps(dict(record, kernels=record["kernels"][:-1])))
    found = {}
    for workers in (None, 3, 8):
        with _watched(tmp_path, job, monkeypatch) as active:
            found[workers] = _refused(job, workers), _opens(active), _judged(active)
        assert not active.violations
    reason = "a NT: the kernel counts of the row, the worker record and its kernel list differ"
    # The second row is refused when it is judged. The plain loop has read two rows by then;
    # with check processes the rows a process each could be parsing have been read (the
    # row judged and at most one per process after it), each with the audits of its
    # helpers, and none after them.
    for workers, rows in ((None, 2), (3, 4), (8, 8)):
        opened = [path for name in names[:rows] for path in job.files[name]]
        assert found[workers] == (reason, opened, names[:2]), workers


# --- a helper that is not accounted for ----------------------------------------------------


def _damaged(path, kind):
    """Change a helper's audit, after its worker returned, in a way the freeze refuses."""
    stored = json.loads(path.read_text())
    if kind == "missing":
        path.unlink()
    elif kind == "not clean":
        path.write_text(json.dumps(dict(stored, clean=False)))
    elif kind == "with a refusal":
        path.write_text(json.dumps(dict(stored, violations=[{"path": "/elsewhere"}])))
    elif kind == "of another process":
        path.write_text(json.dumps(dict(stored, pid=stored["pid"] + 1)))
    elif kind == "unreadable":
        path.write_text("{")
    else:
        path.write_bytes(b"\xff\xfe" + path.read_bytes())  # "not text"


@pooled
@pytest.mark.parametrize(
    "kind",
    ["missing", "not clean", "with a refusal", "of another process", "unreadable", "not text"],
)
def test_a_helper_that_is_not_accounted_for_is_refused_at_its_library_s_turn(
    tmp_path, monkeypatch, taken, kind
):
    job = _job(tmp_path)  # eight rows, two helpers each
    names = job.names
    _damaged(job.root / job.files["a TN"][3], kind)  # the first helper of the third row
    found = []
    for workers in (None, 3, 8):
        with _watched(tmp_path, job, monkeypatch) as active:
            found.append((_refused(job, workers), _opens(active), _judged(active)))
        assert not active.violations
    # The plain loop refuses the third row when it is judged. It has read the two rows
    # before it, and of the third its own files and the audit of its first helper.
    opened = [path for name in names[:2] for path in job.files[name]] + job.files["a TN"][:4]
    assert found[0] == (f"a TN: {UNACCOUNTED}", opened, names[:3])
    # With check processes the refusal is the same, in the third row's turn, of the same files
    # in the same order. No row after it is read, however many processes could parse one.
    assert found[1] == found[0] and found[2] == found[0]
    # The two rows before it were parsed by check processes, each time.
    assert taken == [True] * 4


@pooled
@pytest.mark.parametrize("kind", ["a helper's row", "the audit"])
def test_an_error_of_asking_after_the_helpers_is_the_same_error_in_the_same_turn(
    tmp_path, monkeypatch, taken, kind
):
    job = _job(tmp_path)
    names = job.names
    stored = job.root / job.files["a TN"][1]
    record = json.loads(stored.read_text())
    if kind == "a helper's row":
        record["file_read_audit"]["helpers"][1]["audit"] = "none"  # asked for its file
    else:
        record["file_read_audit"] = 5  # asked whether it lists helpers
    stored.write_text(json.dumps(record))
    found = []
    for workers in (None, 3):
        raised = pytest.raises((AttributeError, TypeError))
        with _watched(tmp_path, job, monkeypatch) as active, _stating(workers), raised as error:
            freeze.freeze(job.root, job.result, job.sha256)
        assert not any((job.root / name).exists() for name in FILES)
        found.append((type(error.value), str(error.value), _opens(active), _judged(active)))
    # The freeze is not refused. The error itself is raised when the third row is judged, after
    # the same reads (the audit of a first helper that is listed as it should be).
    read = 4 if kind == "a helper's row" else 3
    opened = [path for name in names[:2] for path in job.files[name]] + job.files["a TN"][:read]
    assert found[0][1] and found[0][2:] == (opened, names[:3])
    assert found[1] == found[0]
    assert taken == [True, True]


# --- sealed as it was judged ---------------------------------------------------------------


@pooled
def test_a_helper_s_audit_changed_after_it_was_read_ahead_is_sealed_as_it_was_read(
    tmp_path, monkeypatch
):
    job = _job(tmp_path)
    helper = job.root / job.files["a TN"][3]  # the first helper of the third row
    name = helper.relative_to(job.root).as_posix()
    kept, edited = tmp_path / "kept.json", tmp_path / "edited.json"
    kept.write_bytes(helper.read_bytes())
    edited.write_text(json.dumps(dict(json.loads(kept.read_text()), clean=False)))
    monkeypatch.setattr(freeze, "_reconcile", cases.reconcile)
    cases.steer(monkeypatch, {"judged": {"a NN": [[str(edited), str(helper)]]}})
    # Without check processes the third row is read when the second has been judged. The
    # audit is read as it was changed while the first was judged, and the row is refused.
    assert _refused(job, None) == f"a TN: {UNACCOUNTED}"
    # With three check processes it had been read by then, and was clean. The freeze seals
    # the audit it judged, and verification finds the file changed, as for a logic file.
    helper.write_bytes(kept.read_bytes())
    assert _frozen(job, 3)[0]["status"] == "frozen"
    sealed = json.loads((job.root / freeze.RECORD).read_text())["records"]
    assert sealed[name] == hashlib.sha256(kept.read_bytes()).hexdigest()
    mismatch = {"status": "mismatch", "dir": str(job.root), "detail": f"{name}: content changed"}
    assert freeze.verify(job.root) == mismatch


@pooled
def test_a_helper_s_audit_that_was_another_one_while_it_was_read_ahead_is_not_sealed(
    tmp_path, monkeypatch
):
    job = _job(tmp_path)
    helper = job.root / job.files["a TT"][3]  # the first helper of the fourth row
    name = helper.relative_to(job.root).as_posix()
    kept, other = tmp_path / "kept.json", tmp_path / "other.json"
    kept.write_bytes(helper.read_bytes())
    # Another audit a freeze accepts of that helper, clean and of the same process.
    other.write_text(json.dumps(dict(json.loads(kept.read_text()), note="another")))
    monkeypatch.setattr(freeze, "_reconcile", cases.reconcile)
    swapped = {"a NN": [[str(other), str(helper)]], "a NT": [[str(kept), str(helper)]]}
    cases.steer(monkeypatch, {"judged": swapped})
    # With three check processes the fourth row is read between the first row's judgement
    # and the second's. Its helper's audit is the other one then, and the worker's again
    # before its own turn. What the freeze judged is not what the worker wrote, and it
    # seals nothing, because the audit on disk is one it never judged.
    assert _refused(job, 3) == f"{name}: not the bytes its worker wrote"
    assert helper.read_bytes() == kept.read_bytes()
    # The plain loop reads the row in its turn, the worker's audit, and judges and seals it.
    assert _frozen(job, None)[0]["status"] == "frozen"
    assert freeze.verify(job.root)["status"] == "verified"


@pooled
@pytest.mark.parametrize("which", ["record", "audit"])
def test_a_worker_s_file_judged_under_the_name_of_a_helper_s_audit_is_not_hidden_by_it(
    tmp_path, monkeypatch, which
):
    job = _job(tmp_path)
    row = job.files["a TN"]  # the third row
    stored = job.root / row[1 if which == "record" else 2]  # its worker's record, or audit
    helper = job.root / row[3]  # the audit of its first helper
    name = helper.relative_to(job.root).as_posix()
    kept = stored.read_bytes()
    # Another record, or audit, that a freeze accepts of that library.
    other = json.dumps(dict(json.loads(kept), note="another")).encode()
    asked = helpers.unaccounted

    def unaccounted(audit, owner=None, text=None):
        # The row's own files have been read, the worker's as the other one. As its helpers
        # are asked after, that file becomes a link to the audit of the first of them, so the
        # freeze names the helper's audit for it when the row is judged.
        if owner == job.root / row[2] and not stored.is_symlink():
            stored.unlink()
            stored.symlink_to(helper)
        return asked(audit, owner, text)

    def restored():  # the file its worker wrote, before the freeze lists the records
        stored.unlink()
        stored.write_bytes(kept)

    monkeypatch.setattr(helpers, "unaccounted", unaccounted)
    found = {}
    for workers in (None, 3):
        stored.write_bytes(other)
        with _watched(tmp_path, job, monkeypatch, {"a TT": restored}):
            found[workers] = _refused(job, workers)
        assert stored.read_bytes() == kept and not stored.is_symlink()
    # The hash of what was judged as the worker's file stands under the name of the helper's
    # audit, and the audit's own hash does not take its place, so the freeze is refused, with
    # and without check processes. The worker's file on disk is one it never judged.
    refusal = f"{name}: not the bytes its worker wrote"
    assert found == {None: refusal, 3: refusal}


@pooled
def test_a_helper_s_audit_that_was_another_one_is_not_hidden_by_a_file_judged_under_its_name(
    tmp_path, monkeypatch
):
    job = _job(tmp_path)
    row = job.files["a TN"]  # the third row
    audit, helper = job.root / row[2], job.root / row[3]  # its worker's, its first helper's
    name = helper.relative_to(job.root).as_posix()
    kept, clean = audit.read_bytes(), helper.read_bytes()
    # Another audit a freeze accepts of that helper, clean and of the same process.
    other = json.dumps(dict(json.loads(clean), note="another")).encode()
    asked, swapped = helpers.unaccounted, []

    def unaccounted(found, owner=None, text=None):
        # The row's own files have been read, the helper's audit as the worker's. As the
        # helpers are asked after, the helper's audit is the other one.
        if owner == audit and not swapped:
            swapped.append(helper.write_bytes(other))
        return asked(found, owner, text)

    def restored():  # the files their workers wrote, before the freeze lists the records
        audit.unlink()
        audit.write_bytes(kept)
        helper.write_bytes(clean)

    monkeypatch.setattr(helpers, "unaccounted", unaccounted)
    # The worker's audit is a link to the helper's while the row is read and judged, so the
    # freeze reads the helper's audit, which is clean, for it, and names it for it.
    audit.unlink()
    audit.symlink_to(helper)
    with _watched(tmp_path, job, monkeypatch, {"a TT": restored}):
        refusal = _refused(job, 3)
    # The helper's audit was judged ahead as the other one, and as the worker's audit under
    # that same name with the bytes its worker wrote. The second hash does not take the
    # place of the first, and the freeze is refused.
    assert swapped and refusal == f"{name}: not the bytes its worker wrote"
    assert audit.read_bytes() == kept and helper.read_bytes() == clean


# --- what could keep a reader waiting ------------------------------------------------------


@pooled
def test_a_helper_s_audit_that_is_no_regular_file_is_read_in_its_library_s_turn(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path)
    names, row = job.names, job.files["b NN"]  # the fifth row
    helper = job.root / row[3]
    helper.unlink()
    helper.mkdir()
    with _watched(tmp_path, job, monkeypatch) as plain:
        serial = _refused(job, None)
    assert serial == f"b NN: {UNACCOUNTED}"
    with _watched(tmp_path, job, monkeypatch) as active:
        assert _refused(job, 3) == serial
    # The plain loop's opens, once each. What is no regular file was not opened to ask
    # what it is, and nothing the row had read was read again.
    assert _opens(active) == _opens(plain)
    assert _opens(plain) == [path for name in names[:4] for path in job.files[name]] + row[:4]
    # The four rows before it were read ahead, and the row's own files. It was judged when
    # they had been, and the audit read then, by the plain statement, with no check process
    # left; no row after it was read.
    assert active.seen == _stopped(job, names[:4], "b NN", 3, 3) + [("open", row[3])]
    assert all(active.alive[:4]) and active.alive[4:] == [0] and taken == [True] * 4
    assert active.children and all(child["complete"] for child in active.children.values())


@pooled
def test_no_file_is_opened_twice_past_a_helper_s_audit_that_was_no_regular_file(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path)
    names, row = job.names, job.files["a TN"]  # the third row
    helper, kept = job.root / row[4], tmp_path / "kept.json"  # its second helper
    kept.write_bytes(helper.read_bytes())
    with _watched(tmp_path, job, monkeypatch) as plain:
        frozen = _frozen(job, None)
    _thaw(job.root)
    helper.unlink()
    helper.mkdir()

    def restored():  # while the first row is judged, the audit becomes the one its worker wrote
        helper.rmdir()
        os.rename(kept, helper)

    with _watched(tmp_path, job, monkeypatch, {"a NN": restored}) as active:
        assert _frozen(job, 3) == frozen
    # The same freeze, of the files the plain loop opens, once each and in its order. The
    # row's own files and its first helper's audit were read ahead and are not read again;
    # its second helper's is read in the row's turn.
    assert _opens(active) == _opens(plain)
    stopped = _stopped(job, names[:2], "a TN", 3, 4) + [("open", row[4])]
    assert active.seen[: len(stopped)] == stopped
    assert all(active.alive[:2]) and active.alive[2:] == [0] * 6 and taken == [True, True]


@pooled
def test_a_writer_waiting_on_a_helper_s_audit_is_answered_once_as_by_the_plain_loop(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path)
    names, row = job.names, job.files["b NN"]  # the fifth row
    helper = job.root / row[3]  # the audit of its first helper
    # The writer writes a clean audit, of another process than the helper.
    other = json.dumps(dict(json.loads(helper.read_text()), pid=PID)).encode()
    helper.unlink()
    os.mkfifo(helper)
    found, watched, wrote, reasons = {}, {}, [], []
    asked = helpers.unaccounted

    def unaccounted(audit, owner=None, text=None):
        why = asked(audit, owner, text)
        if owner == job.root / row[2]:  # what the row's helpers were found to be
            reasons.append(why)
        return why

    def writer():  # waits in its open until the audit is opened for reading; writes once
        with open(os.open(helper, os.O_WRONLY), "wb") as audit:
            audit.write(other)
        wrote.append(len(other))

    def frozen(workers):
        found[workers] = _refused(job, workers)

    monkeypatch.setattr(helpers, "unaccounted", unaccounted)
    for workers in (None, 3):
        with _threads(writer, functools.partial(frozen, workers)) as (writing, freezing):
            writing.start()  # first, so an open made only to ask what the audit is would find it
            # The writer waits in its open before the freeze starts. Its thread is blocked
            # in that system call, by what the kernel tells of it.
            assert _until(lambda: _opening(writing, os.O_WRONLY | os.O_CLOEXEC))
            with _watched(tmp_path, job, monkeypatch) as watched[workers]:
                freezing.start()
                freezing.join(WAIT)
                waits = freezing.is_alive()
                if waits:  # let it go, it waits for a writer that was answered and has gone
                    os.close(os.open(helper, os.O_WRONLY | os.O_NONBLOCK))
                    freezing.join(WAIT)
        assert not waits, "the freeze waits for a writer its question answered"
    # The writer's one open was met by the read of the row's turn, with and without check
    # processes. What it wrote is no audit of the row's helper, and the row is refused.
    assert found == {None: f"b NN: {UNACCOUNTED}", 3: f"b NN: {UNACCOUNTED}"}
    assert taken == [True] * 4
    # What it wrote was read there, each time. The writer wrote all of it and left, and the
    # helper was found to be what those bytes say, not one without a readable audit.
    assert wrote == [len(other)] * 2
    assert reasons == ["the audit of helper 1 is of another process"] * 2
    # The pipe was opened once by each loop, where the plain loop opens it. With check
    # processes that is in the row's turn, when the four rows before it had been judged and no
    # check process was left, and not before, to ask what it is.
    plain, ahead = watched[None], watched[3]
    assert _opens(plain) == [path for name in names[:4] for path in job.files[name]] + row[:4]
    assert _opens(ahead) == _opens(plain)
    assert ahead.seen == _stopped(job, names[:4], "b NN", 3, 3) + [("open", row[3])]
    assert all(ahead.alive[:4]) and ahead.alive[4:] == [0]


@pooled
def test_a_helper_s_audit_whose_open_would_wait_is_read_in_its_library_s_turn(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path)
    names, row = job.names, job.files["b NN"]  # the fifth row
    helper = job.root / row[3]
    plain = _frozen(job, None)
    _thaw(job.root)
    opened = freeze._opened

    def leased(path):
        """An open without waiting, as a file under another process's write lease answers
        it. The open is made, and would wait."""
        if Path(path) == helper:
            sys.audit("open", os.fspath(path), None, os.O_RDONLY | os.O_NONBLOCK)
            raise BlockingIOError(errno.EWOULDBLOCK, os.strerror(errno.EWOULDBLOCK))
        return opened(path)

    monkeypatch.setattr(freeze, "_opened", leased)
    with _watched(tmp_path, job, monkeypatch) as active:
        assert _frozen(job, 3) == plain
    # A helper that is accounted for is not refused. The audit is read in the row's turn by
    # the plain statement, which waits for what it opens, and the freeze is the plain one.
    stopped = _stopped(job, names[:4], "b NN", 3, 4) + [("open", path) for path in row[3:]]
    assert active.seen[: len(stopped)] == stopped
    assert all(active.alive[:4]) and active.alive[4:] == [0] * 4 and taken == [True] * 4


@pooled
def test_a_helper_s_audit_that_is_a_link_to_a_check_process_s_pipe_is_read_as_without_one(
    tmp_path, monkeypatch, taken
):
    job = _job(tmp_path)
    names, row = job.names, job.files["b NN"]  # the fifth row
    helper = job.root / row[3]
    start, linked, found = coverage._Window.start, [], {}

    def started(self):
        start(self)
        if self.pool is not None and not linked:
            # The check processes run, and the audit becomes a link to the pipe on which this
            # process waits for the first of them to end. Reading it would wait too.
            linked.append(next(iter(self.started.values())).sentinel)
            helper.unlink()
            helper.symlink_to(f"/proc/self/fd/{linked[0]}")

    def refused(workers):  # the job holds a link that names nothing, so only the freeze reads it
        with _stating(workers), pytest.raises(freeze.FreezeError) as error:
            freeze.freeze(job.root, job.result, job.sha256)
        assert not any((job.root / name).exists() for name in FILES)
        return str(error.value)

    def frozen():
        found["refusal"] = refused(3)

    monkeypatch.setattr(coverage._Window, "start", started)
    with _watched(tmp_path, job, monkeypatch) as active, _threads(frozen) as (thread,):
        thread.start()
        thread.join(WAIT)
        assert not thread.is_alive(), "the freeze waits for its own check process"
    monkeypatch.setattr(coverage._Window, "start", start)
    # The four rows before it were parsed by check processes. The audit was not opened
    # while it was a pipe. The row was judged when no check process was left, and the audit
    # read then, where it names no open file.
    assert linked and taken == [True] * 4
    assert active.seen == _stopped(job, names[:4], "b NN", 3, 3) + [("open", row[3])]
    assert all(active.alive[:4]) and active.alive[4:] == [0]
    try:
        left = stat.S_ISFIFO(os.fstat(linked[0]).st_mode)
    except OSError:
        left = False
    assert not left  # the pipe is not left open
    # Without check processes the audit names a descriptor that never is one, and the refusal
    # is the same.
    helper.unlink()
    helper.symlink_to("/proc/self/fd/999999999")
    serial = refused(None)
    assert serial == f"b NN: {UNACCOUNTED}" and found["refusal"] == serial


def _outcome(call):
    try:
        return call()
    except Exception as error:  # noqa: BLE001 - compared with another call's
        return type(error), str(error)


def test_a_helper_s_audit_is_read_ahead_as_the_plain_loop_reads_it(tmp_path, monkeypatch):
    owner, helper = tmp_path / "a_NN.json", tmp_path / "a_NN.helper-1.json"
    listed = {"helper": 1, "exit": 0, "pid": PID, "audit": {"file": str(helper)}}
    audit = {"file": str(owner), "helpers_expected": 1, "helpers": [listed]}
    clean = json.dumps({"clean": True, "violations": [], "pid": PID}).encode()
    contents = {
        None: clean,
        "the audit of helper 1 is not clean": clean.replace(b"true", b"false"),
        "the audit of helper 1 is of another process": clean.replace(b"4200", b"4201"),
        "helper 1 has no readable audit a_NN.helper-1.json": b"\xff" + clean,
    }
    contents = [*contents.items(), (None, clean.replace(b", ", b",\r\n")), (None, b"\n" + clean)]
    for reason, data in contents:
        helper.write_bytes(data)
        read = {}
        ahead = functools.partial(freeze._text_of, read)
        # The text, or the error, of ``read_text``; and what the audit says of the helper.
        plain = _outcome(helper.read_text)
        assert _outcome(lambda: ahead(helper)) == plain
        # What was read is kept with the sha256 of its bytes, and given again unread.
        kept = {helper: (plain, hashlib.sha256(data).hexdigest())}
        assert read == (kept if isinstance(plain, str) else {})
        assert freeze._text_kept({helper: ("kept", "")}, helper) == "kept"
        assert _outcome(lambda: freeze._text_kept({}, helper)) == plain
        assert helpers.unaccounted(audit, owner) == reason
        assert helpers.unaccounted(audit, owner, ahead) == reason
        assert helpers.unaccounted(audit, text=ahead) == reason
    helper.unlink()
    ahead = functools.partial(freeze._text_of, {})
    assert _outcome(lambda: ahead(helper)) == _outcome(helper.read_text)
    assert _outcome(helper.read_text)[0] is FileNotFoundError
    missing = "helper 1 has no readable audit a_NN.helper-1.json"
    assert helpers.unaccounted(audit, owner, ahead) == missing
    assert helpers.unaccounted(audit, owner) == missing
    # The encoding is asked before the file is opened, as ``read_text`` asks it. What
    # asking raises is raised by both, of a file that is not there too.
    said = "'encoding' argument not specified"

    def asked(encoding, stacklevel=2):
        raise EncodingWarning(said)

    with monkeypatch.context() as patched:
        patched.setattr(io, "text_encoding", asked)
        assert _outcome(lambda: ahead(helper)) == _outcome(helper.read_text)
        assert _outcome(helper.read_text) == (EncodingWarning, said)
    # A pipe nobody writes to, a link to it and a directory are not opened, read or waited
    # for. That is the loop's to see, where an error of a read is the helper's.
    pipe, found = tmp_path / "pipe", {}
    os.mkfifo(pipe)

    def others():
        found["pipe"] = _outcome(lambda: ahead(pipe))[0]
        for other, make, remove in (
            ("link", lambda: helper.symlink_to(pipe), helper.unlink),
            ("directory", helper.mkdir, helper.rmdir),
        ):
            make()
            found[other] = _outcome(lambda: ahead(helper))[0]
            found[f"{other}, asked"] = _outcome(lambda: helpers.unaccounted(audit, owner, ahead))[0]
            remove()

    with _watched(tmp_path, types.SimpleNamespace(root=tmp_path), monkeypatch) as active:
        with _threads(others) as (thread,):
            thread.start()
            thread.join(WAIT)
            assert not thread.is_alive(), "a pipe nobody writes to is waited for"
    assert set(found.values()) == {freeze._Other} and len(found) == 5
    assert active.seen == []
    # An open that would wait (a file under a write lease) is the loop's to see as well.
    helper.write_bytes(clean)

    def leased(path):
        raise BlockingIOError(errno.EWOULDBLOCK, os.strerror(errno.EWOULDBLOCK))

    monkeypatch.setattr(freeze, "_opened", leased)
    assert _outcome(lambda: ahead(helper))[0] is freeze._Other
    assert _outcome(lambda: freeze._bytes_of(helper))[0] is BlockingIOError
