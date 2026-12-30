# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A stored external audit is reviewed again when it is loaded, and the freeze seals only the
bytes its workers and the build reported writing; CPU fakes only."""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from kintsugi.advisor import library as advisor_library
from kintsugi.advisor.zeroshot import acceptance, attest, driver, freeze, guard, names, provenance

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
ALL = {"description": f"an Origami library of every data type for {ARCH}", "wait_seconds": 60}
SERVER_PID = os.getpid()
WORKERS = {("a", layout): 4000 + index for index, layout in enumerate(fakes.LAYOUTS)}
TRACER = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
FAILING = {("a", "TN"): {"outcome": "failed", "logic_file": None, "error": "refused"}}


def _build(tmp_path, monkeypatch, traced=True, after=None, cwd=None, **install):
    """A job built through the MCP under a session guard. ``after(out_dir, label, layout,
    record)`` runs once a worker has returned, while the others would still be running;
    ``cwd`` is the starting directory the session records (the fakes record none)."""
    status = TRACER if traced else dict(TRACER, traced=False, pid=None)
    monkeypatch.setattr(attest, "tracer", lambda _path=None: status)
    fakes.install(monkeypatch, **install)
    if cwd is not None:
        monkeypatch.setattr(
            provenance,
            "collect",
            lambda arch, search=None, **_: dict(fakes.complete_provenance(arch, search), cwd=cwd),
        )
    if after is not None:
        plain = fakes.Pool.worker

        def changed(arch, label, layout, out_dir, *rest):
            record = plain(arch, label, layout, out_dir, *rest)
            after(Path(out_dir), label, layout, record)
            return record

        fakes.Pool.worker = changed
    with fakes.session(tmp_path):
        job = fakes.server(tmp_path).handlers.call("kintsugi_build_library", dict(ALL))
    return job, Path(job["result"]["out_dir"])


def _trace(out, extra=(), drop=(), wrapper=()):
    """An strace -f log of the fake job. The server creates each worker, which writes its record
    and exits, and the server writes the job record. ``drop`` omits the workers of these
    layouts; ``wrapper`` are the calls of a process that starts the server."""
    flags = "O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666"
    lines = [f"7 {line}" for line in wrapper]
    if wrapper:
        lines.append(f"7 clone(child_stack=NULL, flags=SIGCHLD) = {SERVER_PID}")
    lines.append(f'{SERVER_PID} execve("/usr/bin/python3", ["python3"], 0x7ffc /* 9 vars */) = 0')
    for (label, layout), pid in WORKERS.items():
        if layout in drop:
            continue
        record = f"{out}/{driver.slug(label)}/record_{layout}.json"
        lines.append(f"{SERVER_PID} clone(child_stack=NULL, flags=SIGCHLD) = {pid}")
        lines.append(f'{pid} openat(AT_FDCWD, "{record}", {flags}) = 5')
        lines.append(f"{pid} +++ exited with 0 +++")
    lines += [f"{SERVER_PID} {line}" for line in extra]
    lines.append(f'{SERVER_PID} openat(AT_FDCWD, "{out}/zero-shot-job.json", {flags}) = 5')
    target = out.parent / "trace.txt"
    target.write_text("".join(line + "\n" for line in lines))
    return target


def _attested(tmp_path, monkeypatch, extra=(), code=0, **build):
    job, out = _build(tmp_path, monkeypatch, pids=WORKERS, **build)
    trace = _trace(out, extra)
    assert attest.main([str(trace), "--job", str(out)]) == code
    return job["result"]["freeze"]["digest"], out, trace


def _stored(out):
    return json.loads((out / attest.OUTPUT).read_text())


def _store(out, document):
    (out / attest.OUTPUT).write_text(json.dumps(document))


def _gate(out):
    return acceptance.check(out)["checks"]["external_audit"]


def _traced_on_disk(job_path):
    """Edit the saved job record so that it says its session ran under a tracer."""
    document = json.loads(job_path.read_text())
    document["file_read_audit"]["session"]["tracer"] = TRACER
    job_path.chmod(0o644)
    job_path.write_text(json.dumps(document))


def _resigned(out, change):
    """Edit the freeze record and sign it again, as whoever can write the job directory can."""
    record, mark = out / freeze.RECORD, out / freeze.MARK
    document = json.loads(record.read_text())
    change(document)
    for path in (record, mark):
        path.chmod(0o644)
    record.write_text(json.dumps(document))
    mark.write_text(provenance.sha256_file(record) + "\n")


# --- the external audit ----------------------------------------------------------------------


def test_attest_keeps_the_trace_and_load_reviews_it_again(tmp_path, monkeypatch):
    digest, out, trace = _attested(tmp_path, monkeypatch)
    stored = _stored(out)
    assert gzip.decompress((out / attest.TRACE).read_bytes()) == trace.read_bytes()
    assert stored["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    assert attest.load(out, digest) == stored and stored["status"] == "clean"
    assert _gate(out) == {"status": "pass", "detail": "clean"}
    # The kept copy, or any gzip trace, can be attested again and gives the same record.
    trace.unlink()
    assert attest.main([str(out / attest.TRACE), "--job", str(out)]) == 0
    assert _stored(out) == stored
    assert freeze.verify(out)["status"] == "verified"  # both files are outside the frozen set


def test_a_forged_audit_of_an_untraced_job_does_not_load(tmp_path, monkeypatch):
    job, out = _build(tmp_path, monkeypatch, traced=False, pids=WORKERS)
    digest = job["result"]["freeze"]["digest"]
    forged = {
        "schema": attest.SCHEMA,
        "freeze_digest": digest,
        "trace_sha256": "0" * 64,
        "initial_cwd": None,
        "status": "clean",
        "lines": 1,
        "events": 1,
        "binding": {"server_pid": -1},
        "violations": [{"call": "openat", "path": "/denied/library.yaml"}],
        "counts": {name: 0 for name in attest.COUNTS},
    }
    (out / "evaluation").mkdir()
    _store(out, forged)
    found = attest.load(out, digest)
    assert found["status"] == "unavailable" and "not kept" in found["reason"]
    assert _gate(out)["status"] == "unavailable"
    # With its trace beside it, the frozen job still says its session was not traced.
    data = _trace(out).read_bytes()
    (out / attest.TRACE).write_bytes(gzip.compress(data))
    _store(out, dict(forged, trace_sha256=hashlib.sha256(data).hexdigest()))
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "did not run under a tracer" in found["reason"]
    assert _gate(out)["status"] == "fail"


@pytest.mark.parametrize(
    "field, edit",
    [
        ("binding", lambda stored: dict(stored["binding"], server_pid=-1)),
        ("binding", lambda stored: dict(stored["binding"], tracer=dict(TRACER, pid=1))),
        ("binding", lambda stored: dict(stored["binding"], tracer=dict(TRACER, traced=1))),
        ("binding", lambda stored: dict(stored["binding"], workers=0)),
        ("binding", lambda stored: dict(stored["binding"], processes=99)),
        ("deny_roots", lambda stored: stored["deny_roots"][:-1] + ["/elsewhere"]),
        ("lines", lambda stored: stored["lines"] + 1),
        ("events", lambda stored: 1),
        ("violations", lambda stored: [{"call": "openat", "path": "/denied/library.yaml"}]),
        ("initial_cwd", lambda stored: "/elsewhere"),
        ("reviewer", lambda stored: None),
        ("reviewer", lambda stored: "anyone"),
    ],
)
def test_an_audit_edited_after_the_review_is_refused(tmp_path, monkeypatch, field, edit):
    digest, out, _ = _attested(tmp_path, monkeypatch)
    stored = _stored(out)
    _store(out, dict(stored, **{field: edit(stored)}))
    found = attest.load(out, digest)
    assert found["status"] == "refused" and f": {field}: not what" in found["reason"]
    assert _gate(out)["status"] == "fail"


def test_an_audit_that_names_another_trace_digest_is_refused(tmp_path, monkeypatch):
    # The kept trace is untouched. Only the digest the record names is edited.
    digest, out, trace = _attested(tmp_path, monkeypatch)
    stored = _stored(out)
    _store(out, dict(stored, trace_sha256="0" * 64))
    assert gzip.decompress((out / attest.TRACE).read_bytes()) == trace.read_bytes()
    found = attest.load(out, digest)
    assert found["status"] == "refused"
    assert found["reason"].endswith("the kept trace is not the one the record names")
    assert _gate(out)["status"] == "fail"


def test_an_audit_that_can_be_read_two_ways_is_not_loaded(tmp_path, monkeypatch):
    digest, out, _ = _attested(tmp_path, monkeypatch)
    text = (out / attest.OUTPUT).read_text()
    listed = '{"violations": [{"call": "openat", "path": "/denied/library.yaml"}],'
    (out / attest.OUTPUT).write_text(listed + text.lstrip()[1:])
    found = attest.load(out, digest)
    assert found["status"] == "unavailable" and "duplicate JSON field" in found["reason"]
    _store(out, dict(json.loads(text), binding=[1]))
    found = attest.load(out, digest)
    assert found["status"] == "unavailable" and "not bound" in found["reason"]
    assert _gate(out)["status"] == "unavailable"


@pytest.mark.parametrize(
    "edit, problem",
    [
        (lambda stored: {"status": "passed"}, "no status or counts"),
        (lambda stored: {"counts": dict(stored["counts"], unparsed=-1)}, "counts are missing"),
    ],
)
def test_an_audit_without_a_status_or_its_counts_is_not_loaded(
    tmp_path, monkeypatch, edit, problem
):
    digest, out, _ = _attested(tmp_path, monkeypatch)
    stored = _stored(out)
    _store(out, dict(stored, **edit(stored)))
    reason = f"malformed external audit: {problem}"
    assert attest.load(out, digest) == {"status": "unavailable", "reason": reason}
    assert _gate(out) == {"status": "unavailable", "detail": reason}


def test_a_path_is_shown_denied_only_by_worker_audits_that_can_be_read(tmp_path):
    held, audits = tmp_path / "held", tmp_path / "audit"
    audits.mkdir()
    session = {"status": "guarded", "deny_roots": [str(held)], "allowed_roots": []}
    job = {"file_read_audit": {"session": session}}
    (audits / "a_NN.json").write_text("{")  # cut off
    (audits / "a_NT.json").write_text("[]")  # JSON, and no audit
    unproven = (False, "the job has no worker audit")
    assert attest.denied_to_synthesis(held / "suite.csv", tmp_path, job) == unproven
    worker = {"denied_roots": [str(held)], "allowed_roots": []}
    (audits / "a_TN.json").write_text(json.dumps(worker))
    proven = (True, "refused by the session guard and all 1 worker guards")
    assert attest.denied_to_synthesis(held / "suite.csv", tmp_path, job) == proven


def test_a_trace_with_violations_cannot_be_recorded_as_clean(tmp_path, monkeypatch):
    denied = f'openat(AT_FDCWD, "{tmp_path}/denied/a.yaml", O_RDONLY) = 3'
    digest, out, _ = _attested(tmp_path, monkeypatch, extra=[denied], code=1)
    stored = _stored(out)
    assert stored["status"] == "violations" and attest.load(out, digest) == stored
    assert _gate(out)["status"] == "fail"
    _store(
        out,
        dict(stored, status="clean", violations=[], counts=dict(stored["counts"], violations=0)),
    )
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "counts, status, violations: not" in found["reason"]


def test_the_starting_directory_comes_from_the_frozen_job(tmp_path, monkeypatch):
    start = tmp_path / "denied"
    relative = 'open("a.yaml", O_RDONLY) = 3'
    digest, out, _ = _attested(tmp_path, monkeypatch, extra=[relative], code=1, cwd=str(start))
    stored = _stored(out)
    assert stored["status"] == "violations" and stored["initial_cwd"] == str(start)
    assert stored["violations"][0]["path"] == str(start / "a.yaml")
    # Read from the parent directory the same trace would be clean, but the record cannot say so.
    counts = dict(stored["counts"], violations=0)
    _store(
        out, dict(stored, initial_cwd=str(tmp_path), status="clean", violations=[], counts=counts)
    )
    found = attest.load(out, digest)
    assert found["status"] == "refused"
    assert "counts, initial_cwd, status, violations: not" in found["reason"]
    assert _gate(out)["status"] == "fail"
    for start in (7, "."):
        _store(out, dict(stored, initial_cwd=start))
        assert "malformed" in attest.load(out, digest)["reason"]


def test_a_clean_audit_with_a_relative_open_loads_from_any_directory(tmp_path, monkeypatch):
    relative = 'open("a.yaml", O_RDONLY) = 3'
    digest, out, _ = _attested(tmp_path, monkeypatch, extra=[relative], cwd=str(tmp_path))
    stored = _stored(out)
    assert stored["status"] == "clean"
    monkeypatch.chdir(out)  # the record holds the absolute path
    assert stored["initial_cwd"] == str(tmp_path) and attest.load(out, digest) == stored
    assert _gate(out) == {"status": "pass", "detail": "clean"}
    # With only the directory edited, it is not the one the frozen job records.
    _store(out, dict(stored, initial_cwd=str(tmp_path / "denied")))
    found = attest.load(out, digest)
    assert found["status"] == "refused" and ": initial_cwd: not what" in found["reason"]
    assert _gate(out)["status"] == "fail"


def test_a_job_without_a_starting_directory_leaves_relative_paths_unresolved(tmp_path, monkeypatch):
    relative = 'open("a.yaml", O_RDONLY) = 3'
    digest, out, _ = _attested(tmp_path, monkeypatch, extra=[relative], code=1)
    stored = _stored(out)
    assert stored["status"] == "inconclusive" and stored["initial_cwd"] is None
    assert stored["unresolved"][0]["path"] == "a.yaml"
    counts = dict(stored["counts"], unresolved=0)
    _store(
        out, dict(stored, initial_cwd=str(tmp_path), status="clean", unresolved=[], counts=counts)
    )
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "initial_cwd" in found["reason"]


def test_the_starting_directory_is_the_servers_not_a_wrappers(tmp_path, monkeypatch):
    _, out = _build(tmp_path, monkeypatch, pids=WORKERS, cwd=str(tmp_path))
    shell = ['execve("/bin/sh", ["sh"], 0x7ffc /* 9 vars */) = 0', 'open("b.yaml", O_RDONLY) = 3']
    assert attest.main([str(_trace(out, wrapper=shell)), "--job", str(out)]) == 1
    stored = _stored(out)
    assert stored["status"] == "inconclusive" and stored["initial_cwd"] is None
    assert [item["path"] for item in stored["unresolved"]] == ["b.yaml"]
    assert attest.main([str(_trace(out)), "--job", str(out)]) == 0
    assert _stored(out)["initial_cwd"] == str(tmp_path)


def test_the_session_records_where_it_started(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Path(provenance.base()["cwd"]).samefile(tmp_path)


def test_a_package_outside_a_checkout_has_no_commit_and_the_verdict_names_it(tmp_path):
    git = tmp_path / "git"  # what git answers outside a checkout
    git.write_text("#!/bin/sh\necho 'fatal: not a git repository' >&2\nexit 128\n")
    git.chmod(0o755)
    found = provenance.git_state(tmp_path, git=str(git))
    reason = "git rev-parse: fatal: not a git repository"
    assert found == {"status": "unavailable", "reason": reason}
    recorded = dict(fakes.complete_provenance(), git=found)
    assert provenance.missing(recorded) == [f"provenance git: {reason}"]


def test_a_copy_of_the_job_carries_its_audit_and_trace(tmp_path, monkeypatch):
    digest, out, trace = _attested(tmp_path, monkeypatch)
    stored = _stored(out)
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    # The trace names the directory the job was built in, which the frozen record states.
    assert attest.load(copy, digest) == stored
    assert _gate(copy)["status"] == "pass"
    (copy / attest.OUTPUT).unlink()
    assert attest.main([str(trace), "--job", str(copy)]) == 0
    assert _stored(copy) == stored


def test_the_kept_trace_has_to_be_the_reviewed_one(tmp_path, monkeypatch):
    digest, out, trace = _attested(tmp_path, monkeypatch)
    stored, kept = _stored(out), out / attest.TRACE
    other = _trace(out, extra=[f'openat(AT_FDCWD, "{tmp_path}/ok.py", O_RDONLY) = 3'])
    kept.write_bytes(gzip.compress(other.read_bytes()))
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "not the one the record names" in found["reason"]
    # A trace whose process ancestry loops, named by the record, is refused and does not crash.
    looped = _trace(out).read_bytes() + b"778 clone() = 779\n779 clone() = 778\n"
    kept.write_bytes(gzip.compress(looped))
    _store(out, dict(stored, trace_sha256=hashlib.sha256(looped).hexdigest()))
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "binding, events, lines: not" in found["reason"]
    kept.write_bytes(b"not gzip")
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "cannot be reviewed" in found["reason"]
    kept.unlink()
    found = attest.load(out, digest)
    assert found["status"] == "unavailable" and "not kept" in found["reason"]
    assert _gate(out)["status"] == "unavailable"


def test_a_trace_over_the_size_limit_is_refused_before_it_is_parsed(tmp_path, monkeypatch, capsys):
    digest, out, trace = _attested(tmp_path, monkeypatch)
    monkeypatch.setattr(attest, "MAX_TRACE", 64)
    found = attest.load(out, digest)
    assert found["status"] == "refused" and "more than 64 bytes" in found["reason"]
    assert attest.main([str(trace), "--job", str(out)]) == 2
    assert "more than 64 bytes" in capsys.readouterr().err


def test_attest_writes_new_files_and_never_through_a_link(tmp_path, monkeypatch, capsys):
    _, out = _build(tmp_path, monkeypatch, pids=WORKERS)
    trace, scratch, directory = _trace(out), tmp_path / "scratch", out / "evaluation"
    scratch.write_text("keep")
    directory.mkdir()
    for name in (attest.OUTPUT, attest.TRACE):
        (out / name).symlink_to(scratch)
    assert attest.main([str(trace), "--job", str(out)]) == 0
    assert scratch.read_text() == "keep"
    assert not any(path.is_symlink() for path in directory.iterdir())
    assert sorted(path.name for path in directory.iterdir()) == [
        "external-audit.json",
        "external-audit.trace.gz",
    ]
    shutil.rmtree(directory)
    outside = tmp_path / "outside"
    outside.mkdir()
    directory.symlink_to(outside)
    assert attest.main([str(trace), "--job", str(out)]) == 2
    assert "is a link" in capsys.readouterr().err and not list(outside.iterdir())


def test_a_failed_worker_is_bound_to_the_trace_too(tmp_path, monkeypatch, capsys):
    _, out = _build(tmp_path, monkeypatch, pids=WORKERS, overrides=FAILING)
    assert attest.main([str(_trace(out, drop=("TN",))), "--job", str(out)]) == 2
    assert "the worker of a TN (pid 4002) is not in the trace" in capsys.readouterr().err
    assert attest.main([str(_trace(out)), "--job", str(out)]) == 0
    assert _stored(out)["binding"]["workers"] == len(fakes.LAYOUTS)


@pytest.mark.parametrize(
    "record, content, words",
    [
        ("a/record_TN.json", "[]", "the worker record a/record_TN.json is not an object"),
        ("a/record_TN.json", "{", "the frozen records cannot be read: "),
        (freeze.JOB, "[]", "the frozen job record is not an object"),
    ],
)
def test_attest_refuses_frozen_records_that_are_no_records(
    tmp_path, monkeypatch, capsys, record, content, words
):
    """The freeze seals the bytes a worker reported, and whoever signs it again seals any job
    record. The review reads what is sealed and refuses what is no record."""

    def rewrite(out_dir, label, layout, written):
        if layout == "TN" and record != freeze.JOB:  # the failed library has no file to reconcile
            (out_dir / record).write_text(content)
            fakes.rewrote(written, out_dir / record)

    _, out = _build(tmp_path, monkeypatch, pids=WORKERS, overrides=FAILING, after=rewrite)
    if record == freeze.JOB:
        (out / record).chmod(0o644)
        (out / record).write_text(content)
        sealed = provenance.sha256_file(out / record)
        _resigned(out, lambda document: document["job_record"].update(sha256=sealed))
    assert freeze.verify(out)["status"] == "verified"
    assert attest.main([str(_trace(out)), "--job", str(out)]) == 2
    assert words in capsys.readouterr().err
    assert not (out / attest.OUTPUT).exists()


def test_attest_refuses_a_job_whose_guards_denied_no_root(tmp_path, monkeypatch, capsys):
    """A server on an empty work directory that names no logic root denies no root, and its
    workers none, so the trace of such a job has nothing to be checked against."""
    monkeypatch.delenv("KINTSUGI_DENY_PATHS", raising=False)
    monkeypatch.setattr(attest, "tracer", lambda _path=None: TRACER)
    fakes.install(monkeypatch, pids=WORKERS)
    plain = fakes.Pool.worker

    def no_root(arch, label, layout, out_dir, *rest):
        record = plain(arch, label, layout, out_dir, *rest)
        audit = Path(record["file_read_audit"]["file"])
        audit.write_text(json.dumps(dict(json.loads(audit.read_text()), denied_roots=[])))
        fakes.rewrote(record, audit)
        return record

    monkeypatch.setattr(fakes.Pool, "worker", no_root)
    with guard.LibraryFree(allowed_roots=[str(tmp_path)]):
        job = fakes.server(tmp_path).handlers.call("kintsugi_build_library", dict(ALL))
    out = Path(job["result"]["out_dir"])
    assert job["result"]["freeze"]["status"] == "frozen"
    assert job["result"]["file_read_audit"]["session"]["deny_roots"] == []
    assert attest.main([str(_trace(out)), "--job", str(out)]) == 2
    assert "the job records no deny roots to check the trace against" in capsys.readouterr().err
    assert not (out / attest.OUTPUT).exists()


def test_the_review_reads_the_job_the_freeze_check_hashed(tmp_path, monkeypatch, capsys):
    _, out = _build(tmp_path, monkeypatch, traced=False, pids=WORKERS)
    trace, check = _trace(out), freeze.verified

    def edited_after_the_check(out_dir):
        found = check(out_dir)
        _traced_on_disk(Path(out_dir) / freeze.JOB)
        return found

    monkeypatch.setattr(freeze, "verified", edited_after_the_check)
    assert attest.main([str(trace), "--job", str(out)]) == 2
    assert "did not run under a tracer" in capsys.readouterr().err


# --- the trace reader ------------------------------------------------------------------------


def _audit(tmp_path, line):
    rules = guard.LibraryFree.recorded([str(tmp_path / "denied")], [])
    return guard.audit_trace([line + "\n"], rules)


def _open_through_a_link(tmp_path, result):
    """A review of one open of an allowed path whose descriptor is ``result``."""
    return _audit(tmp_path, f'7 openat(AT_FDCWD, "/safe/a", O_RDONLY) = {result}')


def test_a_cut_off_descriptor_path_is_not_read_as_a_bare_descriptor(tmp_path):
    whole = _open_through_a_link(tmp_path, f"3<{tmp_path}/denied/file>")
    assert whole["status"] == "violations" and whole["violations"][0]["via"] == "/safe/a"
    denied = f"3<{tmp_path}/denied/file"
    for cut in (denied, f"3<{tmp_path}/den", "3<", f"{denied}) = 7", f"{denied} = 7"):
        found = _open_through_a_link(tmp_path, cut)
        assert found["status"] == "inconclusive" and found["events"] == 0, cut
        assert "without a result" in found["unparsed"][0]["why"]
    assert _open_through_a_link(tmp_path, "3")["status"] == "clean"
    assert _open_through_a_link(tmp_path, "3 <0.000042>")["status"] == "clean"  # strace -T


def test_a_result_is_the_one_after_the_calls_own_arguments(tmp_path):
    # Two processes' lines run together. The first call never closes, and the result at the
    # end of the line belongs to the second.
    glued = (
        f'7 newfstatat(AT_FDCWD</work>, "/etc", {{8 openat(AT_FDCWD</work>, '
        f'"{tmp_path}/denied/a.yaml", O_RDONLY) = 3'
    )
    found = _audit(tmp_path, glued)
    assert found["status"] == "inconclusive" and found["events"] == 0
    for line, value in (
        ('7 open("/safe/x) = 5", O_RDONLY) = 3', 3),
        ('7 openat(9</safe/a(b>, "x", O_RDONLY) = 4', 4),
        ('7 newfstatat(AT_FDCWD, "/safe/a", {st_rdev=makedev(0x88, 0x1), ...}, 0) = 0', 0),
        ("7 clone(child_stack=NULL, flags=SIGCHLD) = 0x10", 16),
    ):
        events = guard._trace_events([line + "\n"])[1]
        assert events[0][4][0] == value and _audit(tmp_path, line)["status"] == "clean", line


def test_a_descriptor_path_with_an_unknown_escape_is_unparsed(tmp_path):
    found = _open_through_a_link(tmp_path, f"3<{tmp_path}/denied/\\q>")
    assert found["status"] == "inconclusive"
    assert found["unparsed"][0]["why"] == "openat: unknown escape in the fd path"


def test_an_ancestry_that_loops_is_not_followed_forever():
    lines = ["778 clone() = 779\n", "779 clone() = 778\n", '779 open("a", O_RDONLY) = 3\n']
    found = guard.audit_trace(lines, initial_cwd="/work")
    assert found["processes"][778]["parent"] == 779 and found["processes"][779]["parent"] == 778
    assert found["status"] == "inconclusive" and found["unresolved"][0]["path"] == "a"


def test_attest_does_not_call_a_cut_off_descriptor_path_clean(tmp_path, monkeypatch):
    cut = f'openat(AT_FDCWD, "/safe/a", O_RDONLY) = 3<{tmp_path}/denied/library) = 7'
    digest, out, _ = _attested(tmp_path, monkeypatch, extra=[cut], code=1)
    assert attest.load(out, digest)["status"] == "inconclusive"
    assert _gate(out)["status"] == "unavailable"


# --- the freeze ------------------------------------------------------------------------------


def _refused(tmp_path, monkeypatch, after=None, **install):
    job, out = _build(tmp_path, monkeypatch, after=after, **install)
    assert job["state"] == "failed" and job["result"]["freeze"]["status"] == "refused"
    assert not (out / "FROZEN").exists() and not (out / "libraries.sha256").exists()
    return job["result"]["verdict"]["reasons"][0]


def test_the_freeze_seals_what_the_workers_reported_writing(tmp_path, monkeypatch):
    job, out = _build(tmp_path, monkeypatch)
    written = job["result"]["written"]
    assert json.loads((out / "zero-shot-job.json").read_text())["written"] == written
    document = json.loads((out / "freeze.json").read_text())
    libraries = dict(
        reversed(line.split("  ")) for line in (out / "libraries.sha256").read_text().splitlines()
    )
    assert written == {**document["records"], **libraries}
    assert len(libraries) == len(fakes.LAYOUTS) and len(written) == 3 * len(fakes.LAYOUTS)
    for item in document["published"]:
        assert item["record_sha256"] == written[item["record"]]
        assert item["audit_sha256"] == written[item["audit"]]
    assert document["job_record"]["sha256"] == freeze._sha(out / "zero-shot-job.json")


def test_the_freeze_refuses_a_library_and_its_record_edited_together(tmp_path, monkeypatch):
    def edit(out_dir, label, layout, record):
        if layout != "NT":
            return
        logic = Path(record["logic_file"])
        logic.write_text(logic.read_text() + "# same header and solutions, other bytes\n")
        validation = dict(record["loader_check"], sha256=freeze._sha(logic))
        stored = {name: value for name, value in record.items() if name != "written"}
        (logic.parent / "record_NT.json").write_text(
            json.dumps(dict(stored, loader_check=validation))
        )

    reason = _refused(tmp_path, monkeypatch, edit)
    assert reason == "freeze: a/gfx1201_NT.yaml: not the bytes its worker wrote"


@pytest.mark.parametrize("rehash", [False, True])
def test_the_freeze_lists_the_solutions_of_the_bytes_it_seals(tmp_path, monkeypatch, rehash):
    """Other solution UIDs in the file and the record only while the freeze parses them."""
    original, parse = {}, freeze._solutions_in

    def swap(out_dir, label, layout, record):
        if layout != "NT":
            return
        logic = Path(record["logic_file"])
        for path in (logic, logic.parent / "record_NT.json"):
            original[path] = path.read_bytes()
            path.write_bytes(original[path].replace(b"0uaNT0", b"wrong0"))
        if rehash:
            path = logic.parent / "record_NT.json"
            stored = json.loads(path.read_text())
            stored["loader_check"]["sha256"] = freeze._sha(logic)
            path.write_text(json.dumps(stored))

    def parsed_then_restored(data):
        found = parse(data)
        if "wrong0" in found:
            for path, content in original.items():
                path.write_bytes(content)
        return found

    monkeypatch.setattr(freeze, "_solutions_in", parsed_then_restored)
    reason = _refused(tmp_path, monkeypatch, swap)
    assert original and reason == (
        "freeze: a/gfx1201_NT.yaml: not the bytes its worker wrote"
        if rehash
        else "freeze: a NT: the file's bytes are not the ones the worker validated and published"
    )


@pytest.mark.parametrize("kind", ["audit", "failed-record", "added", "linked", "removed"])
def test_the_freeze_refuses_records_and_audits_that_changed(tmp_path, monkeypatch, kind):
    def edit(out_dir, label, layout, record):
        if layout != "TT":
            return
        audit = Path(record["file_read_audit"]["file"])
        failed = out_dir / "a" / "record_TN.json"
        if kind == "audit":  # still a clean audit, of another process
            audit.write_text(json.dumps(dict(json.loads(audit.read_text()), pid=1)))
        elif kind == "failed-record":
            failed.write_text(json.dumps(dict(json.loads(failed.read_text()), error=None)))
        elif kind == "added":
            (out_dir / "a" / "record_XX.json").write_text("{}")
        elif kind == "linked":
            (out_dir / "a" / "record_XX.json").symlink_to("record_TT.json")
        else:
            failed.unlink()

    # The TN library fails. It has a record and an audit, and no file for the freeze to check.
    reason = _refused(tmp_path, monkeypatch, edit, overrides=FAILING)
    expected = {
        "audit": "audit/a_TT.json: not the bytes its worker wrote",
        "failed-record": "a/record_TN.json: not the bytes its worker wrote",
        "added": "a/record_XX.json: no worker of the job reported writing it",
        "linked": "a/record_XX.json: a symbolic link, not a file a worker wrote",
        "removed": "a/record_TN.json: its worker reported writing it, but it is not in the job",
    }
    assert reason == f"freeze: {expected[kind]}"


@pytest.mark.parametrize(
    "kind, reason",
    [
        ("gone", "published file {file} is missing or outside {root}"),
        ("another file", "a NT: the worker record names another logic file"),
        ("no solutions", "a NT: unreadable record, audit or logic file: no Solutions list"),
        ("one file twice", "two libraries of the job publish the same logic file"),
    ],
)
def test_the_freeze_refuses_a_library_that_is_not_one_file_of_its_own(
    tmp_path, monkeypatch, kind, reason
):
    names = {}

    def edit(out_dir, label, layout, record):
        if layout != "NT":
            return
        logic = Path(record["logic_file"])
        stored = logic.parent / "record_NT.json"
        names.update(file=logic, root=out_dir)
        if kind == "gone":
            logic.unlink()
        elif kind == "no solutions":
            logic.write_text(f"ArchitectureName: {ARCH}\n")
        else:
            # The record names the file of the NN library, which was built before this one.
            other = json.loads((logic.parent / "record_NN.json").read_text())
            changed = {"logic_file": other["logic_file"]}
            if kind == "one file twice":  # with its digest and kernels, as the worker returns
                changed.update(loader_check=other["loader_check"], kernels=other["kernels"])
                record.update(changed)
            stored.write_text(json.dumps(dict(json.loads(stored.read_text()), **changed)))

    assert _refused(tmp_path, monkeypatch, edit) == "freeze: " + reason.format(**names)


def test_a_record_linked_into_a_frozen_job_fails_verification(tmp_path, monkeypatch):
    _, out = _build(tmp_path, monkeypatch)
    (out / "a").chmod(0o755)
    (out / "a" / "record_XX.json").symlink_to("record_TT.json")
    found = freeze.verify(out)
    assert found["status"] == "mismatch" and "a/record_XX.json: a symbolic link" in found["detail"]


@pytest.mark.parametrize(
    "change, detail",
    [
        ("record added", "a/record_XX.json: not in the frozen records"),
        ("record changed", "a/record_TT.json: content changed"),
        ("list changed", "libraries.sha256 does not match its recorded digest"),
        ("another schema", "unknown freeze schema 'kintsugi.zero-shot-freeze/0'"),
        ("library unlisted", "the published libraries are not the frozen list"),
    ],
)
def test_a_frozen_job_changed_after_the_freeze_fails_verification(
    tmp_path, monkeypatch, change, detail
):
    _, out = _build(tmp_path, monkeypatch)
    assert freeze.verify(out)["status"] == "verified"
    (out / "a").chmod(0o755)
    record, listed = out / "a" / "record_TT.json", out / freeze.LIST
    if change == "record added":
        (out / "a" / "record_XX.json").write_text("{}")
    elif change == "record changed":
        record.chmod(0o644)
        record.write_text(record.read_text() + "\n")
    elif change == "list changed":
        listed.chmod(0o644)
        listed.write_text("".join(listed.read_text().splitlines(True)[1:]))
    elif change == "another schema":  # in the last two, the record is edited and signed again
        _resigned(out, lambda document: document.update(schema="kintsugi.zero-shot-freeze/0"))
    else:
        _resigned(out, lambda document: document["published"].pop())
    found = freeze.verify(out)
    assert found["status"] == "mismatch" and detail in found["detail"], found


def test_the_freeze_refuses_a_worker_that_reports_no_hashes(tmp_path, monkeypatch):
    def forget(out_dir, label, layout, record):
        if layout == "NN":
            del record["written"]

    reason = _refused(tmp_path, monkeypatch, forget)
    assert "a/" in reason and "no worker of the job reported writing it" in reason


@pytest.mark.parametrize("step", ["_record_names", "_read_only"])
def test_the_freeze_seals_the_job_record_the_build_wrote(tmp_path, monkeypatch, capsys, step):
    """The saved job record is edited while the freeze runs, before its check or after it."""
    plain, edited = getattr(freeze, step), []

    def edit_once(path):
        if not edited:
            edited.append(path if step == "_record_names" else path.parent)
            _traced_on_disk(edited[0] / freeze.JOB)
        return plain(path)

    monkeypatch.setattr(freeze, step, edit_once)
    job, out = _build(tmp_path, monkeypatch, traced=False, pids=WORKERS)
    assert edited == [out] and job["state"] == "failed"
    assert job["result"]["verdict"]["reasons"] == [
        (
            "freeze: zero-shot-job.json is not the record the build wrote"
            if step == "_record_names"
            else "freeze: zero-shot-job.json: content changed"
        )
    ]
    assert attest.main([str(_trace(out)), "--job", str(out)]) == 2
    assert "the job's freeze is" in capsys.readouterr().err


def test_freeze_needs_the_digest_of_the_job_record(tmp_path, monkeypatch):
    seal = freeze.freeze
    monkeypatch.setattr(
        freeze, "freeze", lambda out_dir, result, job_sha256=None: seal(out_dir, result)
    )
    assert "is not the record the build wrote" in _refused(tmp_path, monkeypatch)
    # A directory without a job record is not frozen.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(freeze.FreezeError, match="has no zero-shot-job.json"):
        seal(empty, {})
    assert list(empty.iterdir()) == []


def test_a_worker_returns_the_hash_of_each_file_as_it_wrote_it(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import synth

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")  # the worker sets it, and for good

    def synthesize(arch, label, layout, directory, progress=None, **options):
        target = Path(directory) / f"{arch}_{layout}.yaml"
        sha256 = advisor_library.publish(target, b"Solutions: []\n")
        return {
            "type": label,
            "layout": layout,
            "outcome": "built",
            "logic_file": str(target),
            "loader_check": {"status": "accepted", "sha256": sha256},
        }

    monkeypatch.setattr(synth, "synthesize", synthesize)
    out = tmp_path / "job"
    record = driver._worker(ARCH, "f8->b8/f32", "NN", str(out), [], {})
    names = ["audit/f8_b8_f32_NN.json", "f8_b8_f32/gfx1201_NN.yaml", "f8_b8_f32/record_NN.json"]
    assert sorted(record["written"]) == names
    assert record["written"] == {name: freeze._sha(out / name) for name in names}
    assert "written" not in json.loads((out / names[2]).read_text())
    # A library that was not published has no logic file to report.
    monkeypatch.setattr(synth, "synthesize", lambda *_, **__: {"outcome": "failed"})
    record = driver._worker(ARCH, "a", "TT", str(out), [], {})
    assert sorted(record["written"]) == ["a/record_TT.json", "audit/a_TT.json"]


# --- the commands of the runbook -------------------------------------------------------------


@pytest.mark.parametrize(
    "module, arguments, code, said",
    [
        ("freeze", ["verify", "{job}"], 1, '"status": "not frozen"'),
        ("challenge", ["{job}"], 1, "challenge: the job's freeze is not frozen"),
        ("attest", ["{trace}", "--job", "{job}"], 2, "attest: the job's freeze is not frozen"),
        (
            "evaluation",
            ["record", "{job}", "{job}", "--plan-sha256", "0"],
            1,
            "evaluation: the job's freeze is not frozen",
        ),
        ("acceptance", ["{job}"], 1, '"passes": false'),
    ],
)
def test_each_command_of_the_runbook_exits_nonzero_for_a_directory_that_is_not_frozen(
    tmp_path, module, arguments, code, said
):
    """Run with ``python -m``, as the runbook does, so the exit status is the process's."""
    job, trace = tmp_path / "job", tmp_path / "trace.txt"
    job.mkdir()
    trace.write_text("")
    named = [argument.format(job=job, trace=trace) for argument in arguments]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    run = subprocess.run(
        [sys.executable, "-m", f"kintsugi.advisor.zeroshot.{module}", *named],
        capture_output=True,
        text=True,
        timeout=300,
        env=environment,
        check=False,
    )
    assert run.returncode == code, run.stderr[-2000:]
    assert said in run.stdout + run.stderr
    assert list(job.iterdir()) == []  # a refusal writes nothing


# --- a job frozen with earlier names ----------------------------------------------------------


def _cli_built(tmp_path, monkeypatch):
    """A traced job of the fake build by the driver's command line, frozen under today's
    names; the workers have the pids ``_trace`` gives them."""
    monkeypatch.setattr(attest, "tracer", lambda _path=None: TRACER)
    fakes.install(monkeypatch, pids=WORKERS)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    out = tmp_path / "job"
    assert driver.main(["--arch", ARCH, "--out", str(out)]) == 0
    return out.resolve()


def test_a_job_frozen_with_the_earlier_names_verifies_and_is_attested_as_todays(
    tmp_path, monkeypatch
):
    """The freeze check, the reconciliation of each library, the trace review and the check
    that loads it give an earlier job what they give the same job under today's names."""
    out = _cli_built(tmp_path, monkeypatch)
    trace = _trace(out)
    assert attest.main([str(trace), "--job", str(out)]) == 0
    today = {"job": fakes.load(out / freeze.JOB), "check": freeze.verify(out)}
    today.update(audit=_stored(out), gate=_gate(out))
    today["entries"] = [freeze._reconcile(out, row) for row in today["job"]["libraries"]]
    assert today["check"]["status"] == "verified" and today["audit"]["status"] == "clean"
    assert today["gate"] == {"status": "pass", "detail": "clean"}

    fakes.freeze_earlier_names(out)
    # As an earlier build left it, every sealed document holds the earlier names.
    job = fakes.load(out / freeze.JOB)
    assert job["library_free"]["all_library_free"] is True and "file_read_audit" not in job
    assert job["library_free"]["session"]["tracer"] == TRACER
    record = fakes.load(out / "a" / "record_NN.json")
    assert record["library_free_audit"]["library_free"] is True
    assert "file_read_audit" not in record and "clean" not in record["library_free_audit"]
    worker = fakes.load(out / "audit" / "a_NN.json")
    assert worker["library_free"] is True and "clean" not in worker
    assert fakes.load(out / freeze.RECORD)["provenance"]["server"]["library_free"] is True

    # The freeze's hashes are of the bytes on disk, whatever names they hold.
    check = freeze.verify(out)
    assert check["status"] == "verified" and check["digest"] != today["check"]["digest"]
    assert (
        check["verdict"] == today["check"]["verdict"] == {"status": "checks_passed", "reasons": []}
    )
    read = names.current("job", job)
    assert {k: v for k, v in read.items() if k != "written"} == {
        k: v for k, v in today["job"].items() if k != "written"
    }
    # Each library is reconciled with its earlier record and audit as with today's.
    entries = [freeze._reconcile(out, row) for row in read["libraries"]]
    hashed = ("record_sha256", "audit_sha256")
    assert [{k: v for k, v in entry.items() if k not in hashed} for entry in entries] == [
        {k: v for k, v in entry.items() if k not in hashed} for entry in today["entries"]
    ]
    # The audit the job carries is of the freeze it had; the review of the trace gives the
    # same record for this one.
    assert attest.load(out, check["digest"])["status"] == "refused"
    assert attest.main([str(trace), "--job", str(out)]) == 0
    stored = _stored(out)
    assert stored["freeze_digest"] == check["digest"]
    assert dict(stored, freeze_digest=None) == dict(today["audit"], freeze_digest=None)
    assert attest.load(out, check["digest"]) == stored and _gate(out) == today["gate"]
    # An earlier audit that is not clean fails the reconciliation as today's does.
    path = out / "audit" / "a_NN.json"
    path.write_text(json.dumps(dict(worker, library_free=False)))
    with pytest.raises(freeze.FreezeError, match="a NN: the worker's file-read audit is not clean"):
        freeze._reconcile(out, read["libraries"][0])
