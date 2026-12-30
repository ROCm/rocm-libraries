# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Steps of the zero-shot pipeline that a command line also reaches, as MCP tools.

``kintsugi_job_identity``, ``kintsugi_strace_review`` and ``kintsugi_mx_support`` call what
``python -m kintsugi.advisor.zeroshot.identity``, ``attest`` and ``mx`` call. Each test gives
the tool and its command the same job, trace or stand-in probes and compares the two answers,
or the two refusals. CPU fakes only.
"""

import gzip
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import attest, coverage, identity, mx, records
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import INSTRUCTIONS, TOOL_SCHEMAS, InvalidArguments, listed_tools

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .reference import generate
from .test_mechanized import (
    BAR,
    HELP,
    LABEL,
    WORKERS,
    _frozen_job,
    _plan_call,
    _planned,
    _record,
    _rows,
    _trace,
    _traced_job,
    _writable,
    _write,
    build,
)
from .test_mx_command import F8, PRE, verdict
from .test_zero_shot_docs import ENTRY_POINTS, links_the_reference, rendered_tools

ARCH = "gfx1201"
IDENTITY, REVIEW, MX = "kintsugi_job_identity", "kintsugi_strace_review", "kintsugi_mx_support"
TOOLS = (IDENTITY, REVIEW, MX)
DENIED_READ = 'openat(AT_FDCWD, "{}/denied/a.yaml", O_RDONLY) = 3'  # of the session's denied root


@pytest.fixture(autouse=True)
def session_guard(tmp_path):
    """Every test runs under an active guard, as a session that reads no existing logic
    does."""
    with fakes.session(tmp_path) as active:
        yield active


def call(server, name, **arguments):
    return server.handlers.call(name, arguments)


def printed(capsys):
    """The JSON document a command printed."""
    return json.loads(capsys.readouterr().out)


def as_json(document):
    """A tool's answer as the server sends it, and as a command writes it."""
    return json.loads(json.dumps(document, default=str))


def refusal(server, name, **arguments):
    """The refusal a tool call ends in."""
    with pytest.raises(InvalidArguments) as refused:
        call(server, name, **arguments)
    return refused.value


def exchanged(out, other):
    """Put a copy of the job in ``other`` where the job in ``out`` stands, as a process beside
    the server could; returns the function that puts the job of ``out`` back."""
    kept = out.with_name(out.name + "-kept")
    out.rename(kept)
    shutil.copytree(other, out)

    def restore():
        for path in sorted(out.rglob("*"), reverse=True):
            _writable(path)
        shutil.rmtree(out)
        kept.rename(out)

    return restore


def joined(function):
    """``[function()]`` from a thread that is joined. A read that waits for the writer of a
    pipe never returns, and a test must end either way."""
    found = []
    thread = threading.Thread(target=lambda: found.append(function()), daemon=True)
    thread.start()
    thread.join(120)
    return found


# --- the tool surface ------------------------------------------------------------------------


def test_the_server_lists_the_tools_and_the_instructions_and_guides_name_them():
    listed = [tool["name"] for tool in Server("/nonexistent").dispatch("tools/list", {})["tools"]]
    assert listed == [tool["name"] for tool in listed_tools(50)]
    for name in TOOLS:
        assert name in listed and name in INSTRUCTIONS
    # No guide holds a tool table. A reader gets the tools from the generated reference, so
    # each entry point must link the page that says how to build it.
    described = {tool["name"]: tool["description"] for tool in generate.mcp_tools()}
    assert all(described.get(name) for name in TOOLS)
    rendered = rendered_tools()
    assert all(rendered.count(name) == 1 for name in TOOLS)
    for guide in ENTRY_POINTS:
        assert links_the_reference(guide), guide.name
    # The default the schema states is the command's own, which the handler reads.
    limit = TOOL_SCHEMAS[IDENTITY]["properties"]["limit"]
    assert f"(default {identity.LIMIT}, the identity command's)" in limit["description"]


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_refuses_an_unknown_property_and_a_missing_required_one(name):
    assert TOOL_SCHEMAS[name]["additionalProperties"] is False
    required = TOOL_SCHEMAS[name]["required"]
    given = {"job_id": "j", "trace": "t", "arch": ARCH}
    given = {key: value for key, value in given.items() if key in required}
    assert sorted(given) == sorted(required)
    server = Server("/nonexistent")
    with pytest.raises(InvalidArguments, match="not a known field"):
        server.handlers.call(name, dict(given, x=1))
    for missing in given:
        rest = {key: value for key, value in given.items() if key != missing}
        with pytest.raises(InvalidArguments, match=f"{missing} is required"):
            server.handlers.call(name, rest)


@pytest.mark.parametrize("name", [IDENTITY, REVIEW])
def test_a_job_tool_serves_only_a_frozen_zero_shot_job_of_the_session(
    tmp_path, monkeypatch, capsys, name
):
    arguments = {"job_id": "j", "trace": str(tmp_path / "trace.txt")}
    arguments = {k: v for k, v in arguments.items() if k in TOOL_SCHEMAS[name]["properties"]}
    server = fakes.server(tmp_path)
    earlier = "unknown job 'j'; known: none; a job of an earlier session is denied"
    with pytest.raises(InvalidArguments, match=earlier):
        server.handlers.call(name, arguments)
    # A finished job that is no zero-shot build, as every job of a normal-mode server is.
    other = server.jobs.start("library", lambda _job: {"outcome": "partial"}, wait=10)
    not_zero_shot = f"job {other.id} is succeeded, not a finished zero-shot build"
    with pytest.raises(InvalidArguments, match=not_zero_shot):
        server.handlers.call(name, dict(arguments, job_id=other.id))
    # A zero-shot job that published no library was never frozen.
    unbuilt = {("a", layout): {"outcome": "failed", "logic_file": None} for layout in fakes.LAYOUTS}
    fakes.install(monkeypatch, overrides=unbuilt)
    failed = build(server)
    assert failed["state"] == "failed"
    refused = refusal(server, name, **dict(arguments, job_id=failed["job_id"]))
    if name == REVIEW:
        assert str(refused) == f"job {failed['job_id']} was not frozen"
    else:  # in the words of the identity command, which reads the job before anything else
        assert identity.main([failed["result"]["out_dir"]]) == 2
        assert capsys.readouterr().err == f"identity: {refused}\n"
    if name == IDENTITY:  # the job it is compared with is held to the same
        fakes.install(monkeypatch)
        frozen = build(server)
        for second, words in ((other.id, not_zero_shot), ("j", "unknown job 'j'")):
            with pytest.raises(InvalidArguments, match=words):
                call(server, name, job_id=frozen["job_id"], other_job_id=second)


# --- kintsugi_job_identity -------------------------------------------------------------------


def test_one_job_has_the_digest_the_command_prints(tmp_path, monkeypatch, capsys, session_guard):
    stopped = {("a", "NT"): {"minimum_cover": {"integer_status": "Time limit reached"}}}
    server, job, out = _frozen_job(tmp_path, monkeypatch, overrides=stopped)
    known = {"job_id": job["job_id"]}
    found = call(server, IDENTITY, **known)
    assert identity.main([str(out), "--json"]) == 0
    assert as_json(found) == dict(printed(capsys), **known)
    assert identity.main([str(out)]) == 0
    assert capsys.readouterr().out == found["digest"] + "\n"
    assert found["digest"] == identity.digest(identity.view(out))
    assert [item["file"] for item in found["time_limited"]] == ["a/record_NT.json"]
    # A limit is of a comparison, so for one job it changes nothing, as on the command line.
    assert call(server, IDENTITY, limit=0, **known) == found
    # Through the server it is a JSON document and no tool error.
    served = server.call_tool({"name": IDENTITY, "arguments": known})
    assert served["isError"] is False and served["structuredContent"] == as_json(found)
    assert session_guard.violations == []


def test_two_jobs_are_compared_as_the_command_compares_them(tmp_path, monkeypatch, capsys):
    server, first, out = _frozen_job(tmp_path, monkeypatch)
    again = build(server)  # the same request, built a second time
    fakes.install(monkeypatch, labels=("a", "b"))
    wider = build(server)  # another request
    for other, identical in ((again, True), (wider, False)):
        ids = {"job_id": first["job_id"], "other_job_id": other["job_id"]}
        found = call(server, IDENTITY, **ids)
        command = [str(out), other["result"]["out_dir"], "--json"]
        assert identity.main(command) == (0 if identical else 1)
        assert as_json(found) == dict(printed(capsys), **ids)
        assert found["identical"] is identical
        # The verdicts are the ones the two jobs were sealed with.
        assert found["verdicts"] == [job["result"]["verdict"]["status"] for job in (first, other)]
    # The two digests are those each job has alone.
    alone = [call(server, IDENTITY, job_id=job["job_id"])["digest"] for job in (first, wider)]
    assert found["digests"] == alone and alone[0] != alone[1]
    count = found["difference_count"]
    assert count > 1 and len(found["differences"]) == min(count, identity.LIMIT)
    for limit in (0, 1):
        short = call(server, IDENTITY, limit=limit, **ids)
        assert identity.main([*command, "--limit", str(limit)]) == 1
        assert as_json(short) == dict(printed(capsys), **ids)
        assert len(short["differences"]) == limit and short["difference_count"] == count
    # A job compared with itself.
    same = call(server, IDENTITY, job_id=wider["job_id"], other_job_id=wider["job_id"])
    assert same["identical"] and same["digests"] == [alone[1], alone[1]]


def test_identity_refuses_through_the_tool_what_the_command_refuses(tmp_path, monkeypatch, capsys):
    server, job, out = _frozen_job(tmp_path, monkeypatch)
    known = {"job_id": job["job_id"]}
    digest = call(server, IDENTITY, **known)["digest"]
    # A job whose freeze verifies and that the command cannot view, since its scope is not
    # the sealed one. The tool gives the command's reason.
    scope = (out / "scope.json").read_text()
    (out / "scope.json").write_text(json.dumps({"all_types": False, "types": ["b"]}))
    assert call(server, "kintsugi_freeze_check", **known)["status"] == "verified"
    with pytest.raises(InvalidArguments) as refused:
        call(server, IDENTITY, **known)
    assert identity.main([str(out)]) == 2
    assert capsys.readouterr().err == f"identity: {refused.value}\n"
    with pytest.raises(InvalidArguments) as compared:
        call(server, IDENTITY, other_job_id=job["job_id"], **known)
    assert str(compared.value) == str(refused.value)
    (out / "scope.json").write_text(scope)
    assert call(server, IDENTITY, **known)["digest"] == digest
    # A job whose freeze does not verify is refused in the command's words too.
    logic = next(out.glob("*/*.yaml"))
    _writable(logic)
    kept = logic.read_text()
    logic.write_text(kept + "# edited\n")
    refused = refusal(server, IDENTITY, **known)
    assert identity.main([str(out)]) == 2
    assert capsys.readouterr().err == f"identity: {refused}\n"
    logic.write_text(kept)
    assert call(server, IDENTITY, **known)["digest"] == digest


def test_identity_never_waits_for_the_writer_of_a_pipe_in_a_job(tmp_path, monkeypatch, capsys):
    """The command reads a job through descriptors that do not wait, and the tool reads a job
    with nothing else. A pipe put in place of a file is refused at once, also one put there
    between the read of a job and its comparison."""
    from kintsugi.advisor.zeroshot import freeze

    server, job, out = _frozen_job(tmp_path, monkeypatch)
    again = build(server)
    ids = {"job_id": job["job_id"], "other_job_id": again["job_id"]}
    compare = identity.compare
    unpiped = call(server, IDENTITY, **ids)

    def piped_afterwards(*jobs):
        found = compare(*jobs)
        (out / freeze.LIST).unlink()
        os.mkfifo(out / freeze.LIST)
        return found

    # Put there after the last read, it holds nothing up, since no file is read again.
    monkeypatch.setattr(identity, "compare", piped_afterwards)
    assert joined(lambda: call(server, IDENTITY, **ids)) == [unpiped]

    def piped(*jobs):
        (out / freeze.LIST).unlink()
        os.mkfifo(out / freeze.LIST)
        return compare(*jobs)

    monkeypatch.setattr(identity, "compare", piped)  # both jobs are read, then the pipe is put
    (compared,) = joined(lambda: refusal(server, IDENTITY, **ids))
    assert "is not a regular file" in str(compared)
    monkeypatch.setattr(identity, "compare", compare)
    (refused,) = joined(lambda: refusal(server, IDENTITY, job_id=job["job_id"]))
    assert "is not a regular file" in str(refused)
    assert joined(lambda: identity.main([str(out)])) == [2]
    assert capsys.readouterr().err == f"identity: {refused}\n"
    for order in (ids, {"job_id": again["job_id"], "other_job_id": job["job_id"]}):
        (compared,) = joined(lambda: refusal(server, IDENTITY, **order))
        assert "is not a regular file" in str(compared)


def test_identity_is_reported_only_of_the_freeze_the_build_issued(tmp_path, monkeypatch):
    server, first, out = _frozen_job(tmp_path, monkeypatch)
    fakes.install(monkeypatch, labels=("a", "b"))
    wider = build(server)
    other = Path(wider["result"]["out_dir"])
    own, digest = (call(server, IDENTITY, job_id=job["job_id"])["digest"] for job in (first, wider))
    held = f"the directory of job {first['job_id']} holds another freeze"
    pairs = [
        {"job_id": first["job_id"], "other_job_id": wider["job_id"]},
        {"job_id": wider["job_id"], "other_job_id": first["job_id"]},
    ]
    # The other job's files, put where this job's were, are a job the command views, with the
    # other job's digest, and not the freeze this job's build issued.
    restore = exchanged(out, other)
    assert identity.digest(identity.view(out)) == digest
    for asked in ({"job_id": first["job_id"]}, *pairs):
        with pytest.raises(InvalidArguments, match=held):
            call(server, IDENTITY, **asked)
    restore()
    assert call(server, IDENTITY, job_id=first["job_id"])["digest"] == own
    # The same files there only while the job is read, and the job's own back at once. The
    # answer is about what was read. No later look at the directory can pass for it.
    read = identity.frozen_view

    def while_exchanged(job_dir):
        back = exchanged(out, other) if Path(job_dir) == out else None
        try:
            return read(job_dir)
        finally:
            if back:
                back()

    monkeypatch.setattr(identity, "frozen_view", while_exchanged)
    for asked in ({"job_id": first["job_id"]}, *pairs):
        with pytest.raises(InvalidArguments, match=held):
            call(server, IDENTITY, **asked)
    monkeypatch.setattr(identity, "frozen_view", read)
    # Read as the build's, and exchanged for the comparison alone. The comparison is not of
    # the two builds, and the tool says so.
    compare = identity.compare

    def comparing_the_other(*jobs):
        back = exchanged(out, other)
        try:
            return compare(*jobs)
        finally:
            back()

    monkeypatch.setattr(identity, "compare", comparing_the_other)
    for asked in pairs:
        with pytest.raises(InvalidArguments, match="a job changed while it was compared"):
            call(server, IDENTITY, **asked)
    monkeypatch.setattr(identity, "compare", compare)
    found = call(server, IDENTITY, **pairs[0])
    assert found["digests"] == [own, digest] and not found["identical"]


# --- kintsugi_strace_review ------------------------------------------------------------------


def test_the_trace_review_writes_the_record_the_command_writes(tmp_path, monkeypatch, capsys):
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    known = {"job_id": job["job_id"]}
    for extra, status, code in (
        ([], "clean", 0),
        (['openat(AT_FDCWD, "x.yaml", O_RDONLY) = 3'], "inconclusive", 1),  # no initial cwd
        (["not a syscall line"], "inconclusive", 1),
        ([DENIED_READ.format(tmp_path)], "violations", 1),
    ):
        trace = _trace(out, WORKERS, extra=extra)
        found = call(server, REVIEW, trace=trace, **known)
        assert found["status"] == status
        assert found["freeze_digest"] == job["result"]["freeze"]["digest"]
        stored = fakes.load(out / attest.OUTPUT)
        assert as_json(found) == dict(stored, **known)
        assert gzip.decompress((out / attest.TRACE).read_bytes()) == Path(trace).read_bytes()
        # The command on the same trace writes the same record, with the status its exit code
        # names.
        assert attest.main([trace, "--job", str(out)]) == code
        assert capsys.readouterr().out == f"{status}: {stored['counts']}\n"
        assert fakes.load(out / attest.OUTPUT) == stored
    # A gzip copy of a trace is read as the command reads it.
    clean = Path(_trace(out, WORKERS))
    packed = tmp_path / "trace.txt.gz"
    packed.write_bytes(gzip.compress(clean.read_bytes()))
    plain = call(server, REVIEW, trace=str(clean), **known)
    assert plain["status"] == "clean" and call(server, REVIEW, trace=str(packed), **known) == plain
    served = server.call_tool({"name": REVIEW, "arguments": dict(known, trace=str(packed))})
    assert served["isError"] is False and served["structuredContent"] == as_json(plain)
    # The name it is given says whether a trace is gzip, also when the name is a link to a
    # file without the suffix. The tool reads what the command reads.
    bare = tmp_path / "packed-trace"
    packed.rename(bare)
    alias = tmp_path / "alias.gz"
    alias.symlink_to(bare)
    assert call(server, REVIEW, trace=str(alias), **known) == plain
    assert attest.main([str(alias), "--job", str(out)]) == 0
    assert dict(fakes.load(out / attest.OUTPUT), **known) == as_json(plain)
    # Without the suffix the same bytes are no trace, for the tool as for the command.
    refused = refusal(server, REVIEW, trace=str(bare), **known)
    assert attest.main([str(bare), "--job", str(out)]) == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"attest: {refused}"


@pytest.mark.parametrize(
    "drop, words",
    [
        ("job", "no traced process wrote the job record"),
        ("record", "is not seen writing its record"),
        ("clone", "does not descend from the server"),
        ("exit", "ends before the worker"),
    ],
)
def test_the_trace_review_refuses_a_trace_that_is_not_of_the_job(
    tmp_path, monkeypatch, capsys, drop, words
):
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    trace = _trace(out, WORKERS, drop=(drop,))
    with pytest.raises(InvalidArguments, match=words) as refused:
        call(server, REVIEW, job_id=job["job_id"], trace=trace)
    assert attest.main([trace, "--job", str(out)]) == 2
    assert capsys.readouterr().err == f"attest: {refused.value}\n"
    assert not (out / attest.OUTPUT).exists() and not (out / attest.TRACE).exists()


def test_the_trace_review_refuses_an_untraced_job_and_a_trace_it_cannot_read(
    tmp_path, monkeypatch, capsys
):
    server, job, out = _traced_job(tmp_path, monkeypatch, traced=False)
    whole = Path(_trace(out))
    cut = tmp_path / "cut.gz"
    cut.write_bytes(gzip.compress(whole.read_bytes())[:-12])
    noise = tmp_path / "noise.gz"
    noise.write_bytes(b"not a gzip file")
    for trace, words in (
        (whole, "did not run under a tracer"),
        (tmp_path / "no-trace.txt", "No such file"),
        (cut, "Compressed file ended"),
        (noise, "Not a gzipped file"),
    ):
        refused = refusal(server, REVIEW, job_id=job["job_id"], trace=str(trace))
        assert words in str(refused)
        assert attest.main([str(trace), "--job", str(out)]) == 2
        assert capsys.readouterr().err == f"attest: {refused}\n"
    # What is no regular file is not opened. A pipe would hold the call until it had a writer.
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for trace in (pipe, tmp_path):
        (refused,) = joined(lambda: refusal(server, REVIEW, job_id=job["job_id"], trace=str(trace)))
        assert str(refused) == "trace is not a regular file"
    # A link that leads back to itself is refused by both, whatever raises it in either.
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    refusal(server, REVIEW, job_id=job["job_id"], trace=str(loop))
    for trace in (tmp_path, loop):
        assert attest.main([str(trace), "--job", str(out)]) == 2
    assert not (out / attest.OUTPUT).exists() and not (out / attest.TRACE).exists()


def test_a_review_writes_nothing_through_a_link_and_waits_for_no_pipe(
    tmp_path, monkeypatch, capsys
):
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    known = dict(job_id=job["job_id"], trace=_trace(out, WORKERS))
    # With a file where the audit's directory would be, the tool refuses in the command's words.
    (out / "evaluation").write_text("taken")
    refused = refusal(server, REVIEW, **known)
    assert attest.main([known["trace"], "--job", str(out)]) == 2
    assert capsys.readouterr().err == f"attest: {refused}\n"
    assert (out / "evaluation").read_text() == "taken"
    # A link to a directory outside the server's roots. Nothing is written through it, not
    # even the lock file of the evaluation, before the command refuses the link.
    (out / "evaluation").unlink()
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (out / "evaluation").symlink_to(outside)
    refused = refusal(server, REVIEW, **known)
    assert "is a link" in str(refused) and not list(outside.iterdir())
    assert attest.main([known["trace"], "--job", str(out)]) == 2
    assert capsys.readouterr().err == f"attest: {refused}\n" and not list(outside.iterdir())
    # A lock file that is a pipe, or a link, is refused at once, and nothing is written.
    (out / "evaluation").unlink()
    (out / "evaluation").mkdir()
    lock = out / records.DIRECTORY / records.LOCK
    for make in (os.mkfifo, lambda path: path.symlink_to(outside / "lock")):
        make(lock)
        (refused,) = joined(lambda: refusal(server, REVIEW, **known))
        assert str(refused) == "evaluation/.lock is not a regular file"
        lock.unlink()
    assert not list(outside.iterdir()) and not list((out / "evaluation").iterdir())
    assert call(server, REVIEW, **known)["status"] == "clean"


def test_a_review_is_of_the_file_it_opened_whatever_its_name_leads_to_afterwards(
    tmp_path, monkeypatch, session_guard
):
    """The trace is replaced between the tool's check and the reader's read. The tool opens
    the trace once and hands the reader that open file."""
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"  # a trace with a denied read
    outside.write_bytes(
        Path(_trace(out, WORKERS, extra=[DENIED_READ.format(tmp_path)])).read_bytes()
    )
    named = Path(_trace(out, WORKERS))
    checked = named.read_bytes()
    review, names = attest.attest, []

    def exchanging(trace, job_dir):
        names.append(Path(trace))
        named.unlink()
        named.symlink_to(outside)  # as a process beside the server could
        return review(trace, job_dir)

    monkeypatch.setattr(attest, "attest", exchanging)
    opened = dict(session_guard.accessed)
    found = call(server, REVIEW, job_id=job["job_id"], trace=str(named))
    assert found["status"] == "clean"
    assert found["trace_sha256"] == hashlib.sha256(checked).hexdigest()
    # The kept copy has the reader's own name and holds what was reviewed.
    assert gzip.decompress((out / attest.TRACE).read_bytes()) == checked
    # The reader was given a name of the open file, in a directory of that call inside the
    # work directory, with the suffix of the given name. The session's guard, whose rules
    # saw that name and the file behind it, counted the given name opened once, by the tool,
    # and what it leads to afterwards never.
    (name,) = names
    assert name.parent.parent == tmp_path and name.name == "trace.txt" and not name.parent.exists()
    assert session_guard.accessed[str(name)] == 1
    assert session_guard.accessed[str(named)] == opened[str(named)] + 1
    assert session_guard.accessed[str(outside)] == opened[str(outside)] == 1
    assert session_guard.violations == []


def at_the_open(monkeypatch, paths, before=None, read=None, after=None):
    """Run ``before`` once just before one of ``paths`` is opened with ``os.open``, ``read``
    once just before the kernel is asked for the path of a file this process has open, and
    ``after`` once just after it answered. These are the moments at which a process beside
    the server would have to exchange a name. Returns the list of the paths that were opened."""
    real_open, real_readlink, own = os.open, os.readlink, f"/proc/{os.getpid()}/fd/"
    steps, opened = {"before": before, "read": read, "after": after}, []

    def run(moment):
        step, steps[moment] = steps[moment], None
        if step:
            step()

    def opening(path, *arguments, **options):
        if isinstance(path, str) and path in paths:
            run("before")
            opened.append(path)
        return real_open(path, *arguments, **options)

    def reading(path, *arguments, **options):
        if not (opened and isinstance(path, str) and path.startswith(own)):
            return real_readlink(path, *arguments, **options)
        run("read")
        found = real_readlink(path, *arguments, **options)
        run("after")
        return found

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "readlink", reading)
    return opened


def test_a_file_opened_through_an_exchanged_directory_is_refused_by_its_own_path(
    tmp_path, monkeypatch, session_guard
):
    """A directory on the trace's path becomes a link to one outside the roots just before the
    open, and the path of what was opened is made to lead back into the work directory just
    after the kernel gave it. The rule is asked of that path as it is written."""
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    clean = Path(_trace(out, WORKERS)).read_bytes()
    spot, kept = tmp_path / "spot", tmp_path / "kept"
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    for directory in (spot, outside):
        directory.mkdir()
        (directory / "trace.txt").write_bytes(clean)  # a clean trace of the job in each

    def lead_outside():
        spot.rename(kept)
        spot.symlink_to(outside)

    def lead_back():
        outside.rename(outside.with_name(f"{outside.name}-moved"))
        outside.symlink_to(kept)

    named = spot / "trace.txt"
    opened = at_the_open(monkeypatch, {str(named)}, before=lead_outside, after=lead_back)
    refused = refusal(server, REVIEW, job_id=job["job_id"], trace=str(named))
    assert "trace must be inside the work directory or an evaluation root" in str(refused)
    assert opened == [str(named)] and spot.is_symlink() and outside.is_symlink()  # both made
    # Of the review the job holds the lock file it waited on, and nothing else.
    assert [path.name for path in (out / records.DIRECTORY).iterdir()] == [records.LOCK]
    assert session_guard.violations == []


def test_a_name_exchanged_twice_around_the_open_is_never_opened(tmp_path, monkeypatch):
    """The name is a link outside the roots to a file inside them. It is exchanged for a
    regular file outside the roots just before the open, and exchanged back just after the
    kernel gave the path of what was opened. The tool opens the path the rule accepted, not
    the name, so the review is of the file inside the roots."""
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    name, other = outside / "x", outside / "y"
    harmless = f'openat(AT_FDCWD, "{tmp_path}/ok.py", O_RDONLY) = 3'
    other.write_bytes(Path(_trace(out, WORKERS, extra=[harmless])).read_bytes())  # clean too
    inside = Path(_trace(out, WORKERS))
    accepted = inside.read_bytes()
    assert other.read_bytes() != accepted
    name.symlink_to(inside)

    def exchange():
        spare = outside / "z"
        name.rename(spare)
        other.rename(name)
        spare.rename(other)

    opened = at_the_open(monkeypatch, {str(name), str(inside)}, before=exchange, after=exchange)
    found = call(server, REVIEW, job_id=job["job_id"], trace=str(name))
    assert opened == [str(inside)] and name.is_symlink() and not other.is_symlink()
    assert found["status"] == "clean"
    assert found["trace_sha256"] == hashlib.sha256(accepted).hexdigest()
    assert gzip.decompress((out / attest.TRACE).read_bytes()) == accepted


def test_a_trace_removed_while_it_is_opened_is_refused(tmp_path, monkeypatch):
    """A file without a name cannot be held to the rule by its path. The kernel gives the last
    one with a mark, and anything could stand under that text by then."""
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    named = Path(_trace(out, WORKERS))
    opened = at_the_open(monkeypatch, {str(named)}, read=named.unlink)
    refused = refusal(server, REVIEW, job_id=job["job_id"], trace=str(named))
    assert str(refused) == f"trace was removed while it was opened: {named} (deleted)"
    assert opened == [str(named)] and not named.exists()
    assert [path.name for path in (out / records.DIRECTORY).iterdir()] == [records.LOCK]


def test_a_trace_exchanged_while_a_review_waits_for_its_turn_is_checked_as_it_is_then(
    tmp_path, monkeypatch, session_guard
):
    """The review takes the evaluation lock, as planning and recording do, and opens the
    trace only then. A trace replaced while it waited is the one that is checked."""
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    named = Path(_trace(out, WORKERS))
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_bytes(named.read_bytes())
    found = []
    thread = threading.Thread(
        target=lambda: found.append(
            refusal(server, REVIEW, job_id=job["job_id"], trace=str(named))
        ),
        daemon=True,
    )
    with records.locked(out):  # as a call that plans or records holds it
        thread.start()
        thread.join(1.0)
        assert thread.is_alive() and not (out / attest.OUTPUT).exists()
        named.unlink()
        named.symlink_to(outside)
        counted = session_guard.accessed.get(str(named))
    thread.join(60)
    assert not thread.is_alive()
    (refused,) = found
    assert "trace must be inside the work directory or an evaluation root" in str(refused)
    assert session_guard.accessed[str(outside)] == 1  # written by this test, never opened
    assert session_guard.accessed.get(str(named)) == counted  # nor through the given name
    assert not (out / attest.OUTPUT).exists() and session_guard.violations == []


def test_an_acceptance_check_during_a_review_waits_for_the_whole_record(tmp_path, monkeypatch):
    """An acceptance check that ran between the two files a review replaces would read the
    kept trace of that review with the record of the one before."""
    from kintsugi import schema

    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    known = {"job_id": job["job_id"]}
    first = call(server, REVIEW, trace=_trace(out, WORKERS), **known)
    harmless = f'openat(AT_FDCWD, "{tmp_path}/ok.py", O_RDONLY) = 3'
    second = _trace(out, WORKERS, extra=[harmless])  # another clean trace
    write, threads, waited, checks = schema.atomic_write, [], [], []

    def check():
        checks.append(call(server, "kintsugi_acceptance_check", **known))

    def between(path, data, **options):
        write(path, data, **options)
        if Path(path).name == attest.TRACE.name and not threads:
            # The kept trace is this review's, and the record the earlier review's.
            threads.append(threading.Thread(target=check, daemon=True))
            threads[0].start()
            threads[0].join(1.0)
            waited.append(threads[0].is_alive())

    monkeypatch.setattr(schema, "atomic_write", between)
    review = call(server, REVIEW, trace=second, **known)
    assert review["status"] == first["status"] == "clean"
    assert review["trace_sha256"] != first["trace_sha256"]
    threads[0].join(60)
    assert waited == [True] and not threads[0].is_alive()
    assert checks[0]["checks"]["external_audit"] == {"status": "pass", "detail": "clean"}


def test_the_trace_is_read_only_inside_the_servers_roots(tmp_path, monkeypatch, session_guard):
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    known = {"job_id": job["job_id"]}
    inside = Path(_trace(out, WORKERS))
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_bytes(inside.read_bytes())
    link = tmp_path / "linked-trace.txt"
    link.symlink_to(outside)
    rule = "trace must be inside the work directory or an evaluation root"
    opened = dict(session_guard.accessed)  # every path the session opened so far, with a count
    for path in (outside, link, Path("/proc/self/environ"), Path("../outside.txt")):
        with pytest.raises(InvalidArguments, match=rule):
            call(server, REVIEW, trace=str(path), **known)
    denied = tmp_path / "denied" / "trace.txt"  # the session cannot even create it
    with pytest.raises(
        InvalidArguments, match="trace is denied to this server, which reads no existing logic"
    ) as refused:
        call(server, REVIEW, trace=str(denied), **known)
    assert "python -m kintsugi.advisor.zeroshot.attest" in str(refused.value)
    # Refused without opening the file. The session opened none of them, and the one this
    # test wrote no more often than before. Nothing was written for the job.
    names = (outside, link, "/proc/self/environ", os.path.abspath("../outside.txt"), denied)
    assert all(session_guard.accessed.get(str(name)) == opened.get(str(name)) for name in names)
    assert opened.get(str(outside)) == 1 and str(denied) not in session_guard.accessed
    assert session_guard.violations == [] and not (out / attest.OUTPUT).exists()
    # The other inputs are sent to their own command line.
    with pytest.raises(InvalidArguments, match="dataset is denied to this") as dataset:
        _plan_call(server, job, dataset=str(denied))
    assert str(dataset.value).endswith("with python -m kintsugi.advisor.zeroshot.evaluation")
    # A root the operator gave the server makes the same file readable.
    server.evaluation_roots = [tmp_path.parent]
    assert call(server, REVIEW, trace=str(outside), **known)["status"] == "clean"
    assert call(server, REVIEW, trace=str(link), **known)["status"] == "clean"
    assert session_guard.violations == []


def test_the_external_audit_check_passes_in_a_session_that_used_only_the_tools(
    tmp_path, monkeypatch
):
    server, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    known = {"job_id": job["job_id"]}
    assert call(server, "kintsugi_freeze_check", **known)["status"] == "verified"
    before = call(server, "kintsugi_acceptance_check", **known)
    assert before["checks"]["external_audit"] == {
        "status": "unavailable",
        "detail": "no external audit (attest the server's trace)",
    }
    assert "external_audit" in before["not_passed"]
    assert call(server, REVIEW, trace=_trace(out, WORKERS), **known)["status"] == "clean"
    after = call(server, "kintsugi_acceptance_check", **known)
    assert after["checks"]["external_audit"] == {"status": "pass", "detail": "clean"}
    assert "external_audit" not in after["not_passed"]
    # Every other check is as it was. The review decides this one alone.
    others = {n: c for n, c in after["checks"].items() if n != "external_audit"}
    assert others == {n: c for n, c in before["checks"].items() if n != "external_audit"}
    # A later review replaces the record, and the check follows it.
    read = _trace(out, WORKERS, extra=[DENIED_READ.format(tmp_path)])
    assert call(server, REVIEW, trace=read, **known)["status"] == "violations"
    failed = call(server, "kintsugi_acceptance_check", **known)
    assert failed["checks"]["external_audit"]["status"] == "fail"


@pytest.mark.generator
def test_a_session_passes_its_acceptance_check_through_the_tools_alone(tmp_path, monkeypatch):
    status = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: status)
    server, job, out, plan = _planned(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    known = {"job_id": job["job_id"]}
    receipt = plan["plan_sha256"]
    assert (
        _record(server, job, _write(out, _rows(out, receipt)), receipt)["status"] == "checks_passed"
    )
    blocked = call(server, "kintsugi_acceptance_check", **known)
    assert not blocked["passes"] and blocked["not_passed"] == ["external_audit"]
    review = call(server, REVIEW, trace=_trace(out, label=LABEL), **known)
    assert review["status"] == "clean"
    passed = call(server, "kintsugi_acceptance_check", **known)
    assert passed["passes"] and passed["not_passed"] == []


# --- kintsugi_mx_support ---------------------------------------------------------------------


@pytest.fixture
def mx_probes(monkeypatch):
    """Stand-ins for the per-case probes of the MX report, as ``test_mx_command`` has them.
    The API accepts the cases of the returned ``{case: verdict}`` and refuses every other
    one, an accepted case is answered from it, and the toolchain answers for any
    architecture. No cache directory, and no listing of another test."""
    answers = {}

    def api(arch, wanted):
        if wanted in answers:
            return {"status": "pass", "reason": "accepted", "source": "stand-in"}
        return {"status": "excluded", "reason": "refused by the stand-in", "source": "stand-in"}

    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "asm_caps", lambda arch: {"HasMFMA": True})
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    monkeypatch.setattr(mx, "api", api)
    monkeypatch.setattr(mx, "verdict", lambda arch, wanted: answers[wanted])
    monkeypatch.setattr(mx, "_MATRIX", {})
    monkeypatch.setenv(mx.WORKERS_ENV, "1")  # in this process, where the stand-ins are
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    return answers


@needs_generator
def test_the_mx_report_is_the_one_the_command_writes(mx_probes, tmp_path):
    served, gap = (mx.Case(F8, op, PRE, PRE, mx.COLUMN, mx.COLUMN) for op in ("TN", "NN"))
    ruled = mx.Case(F8, "TN", PRE, PRE, "swizzled", mx.COLUMN)
    mx_probes[served] = verdict(served)
    mx_probes[ruled] = verdict(ruled, "excluded", "generation", "no kernel", kind="rule")
    server = fakes.server(tmp_path)
    written = tmp_path / "mx.json"
    for types, complete in (([F8], True), (None, True), ([F8], False)):
        if not complete:
            mx_probes[gap] = verdict(gap, "gap", "scoring", "the scorer ranks no MX block")
            mx._MATRIX.clear()  # as a later process, which lists the type again
        asked = {} if types is None else {"types": types}
        found = call(server, MX, arch=ARCH, **asked)
        options = [option for label in types or [] for option in ("--type", label)]
        code = mx.main(["--arch", ARCH, *options, "--output", str(written)])
        assert code == (0 if complete else 1) and found["complete"] is complete
        assert as_json(found) == json.loads(written.read_text())
        assert found["schema"] == "kintsugi.mx-coverage/2" and found["arch"] == ARCH
        assert found["served"] == [mx.case_id(served)]
        assert found["axes"] == mx.axes() and found["labels"] == (1 if types else len(mx.labels()))
    assert [item["case"] for item in found["gaps"]] == [mx.case_id(gap)]
    # No type named is every type, as the command without a type, and so is an empty list.
    assert call(server, MX, arch=ARCH, types=[]) == call(server, MX, arch=ARCH)
    assert call(server, MX, arch=ARCH)["labels"] == len(mx.labels())
    reply = server.call_tool({"name": MX, "arguments": {"arch": ARCH, "types": [F8]}})
    assert reply["isError"] is False
    assert reply["structuredContent"] == json.loads(written.read_text())


@needs_generator
def test_one_mx_case_has_the_verdict_the_command_prints(tmp_path, monkeypatch, capsys):
    """A request hipBLASLt itself refuses needs no probe. Its verdict is the product's own."""
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    server = fakes.server(tmp_path)
    case = f"{F8} NN {PRE}+{PRE} swizzled/column"
    found = call(server, MX, arch=ARCH, case=case)
    assert mx.main(["--arch", ARCH, "--case", case]) == 0
    assert as_json(found) == printed(capsys)
    assert (found["case"], found["status"], found["stage"]) == (case, "excluded", "api")
    # The case alone is answered, also beside types, as on the command line.
    assert call(server, MX, arch=ARCH, case=case, types=["no such type"]) == found
    assert mx.main(["--arch", ARCH, "--type", "no such type", "--case", case]) == 0
    assert printed(capsys) == as_json(found)


@needs_generator
def test_the_mx_tool_refuses_a_type_or_case_the_command_refuses(mx_probes, tmp_path, capsys):
    server = fakes.server(tmp_path)
    plain = "f32->f32/f32"  # a data type without an MX case
    for asked, options, words in (
        ({"types": [F8, plain]}, ["--type", F8, "--type", plain], "not MX labels"),
        ({"case": "fp4->f32/f32 NX none+none column/column"}, None, "not an MX case"),
        ({"case": "fp4"}, None, "not an MX case"),
    ):
        refused = refusal(server, MX, arch=ARCH, **asked)
        assert words in str(refused)
        assert mx.main(["--arch", ARCH, *(options or ["--case", asked["case"]])]) == 2
        said = capsys.readouterr()
        assert said.err == f"mx: {refused}\n" and not said.out


def test_the_mx_tool_refuses_an_architecture_without_a_toolchain(tmp_path, monkeypatch, capsys):
    def no_assembler(arch):
        raise coverage.CoverageError(f"the {arch} assembler refused TensileLite's fp32 kernel")

    monkeypatch.setattr(coverage, "preflight", no_assembler)
    server = fakes.server(tmp_path)
    for asked, options in (({}, []), ({"case": "any text"}, ["--case", "any text"])):
        refused = refusal(server, MX, arch=ARCH, **asked)
        assert str(refused) == f"the {ARCH} assembler refused TensileLite's fp32 kernel"
        assert mx.main(["--arch", ARCH, *options]) == 2
        said = capsys.readouterr()
        assert said.err == f"mx: {refused}\n" and not said.out
    # Without the generator's modules the tool refuses too, and says what is missing.

    def no_generator(arch):
        raise ModuleNotFoundError("No module named 'rocisa'")

    monkeypatch.setattr(coverage, "preflight", no_generator)
    for asked in ({}, {"case": "any text"}, {"types": ["any type"]}):
        refused = refusal(server, MX, arch=ARCH, **asked)
        assert str(refused) == "TensileLite's generator is not importable: No module named 'rocisa'"
    # A name that is no architecture is refused by the schema, before anything runs.
    with pytest.raises(InvalidArguments, match="arguments.arch does not match"):
        server.handlers.call(MX, {"arch": "../gfx1201"})
