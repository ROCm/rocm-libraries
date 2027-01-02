# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Library-free attestation of a zero-shot job. It has two parts, the session's in-process
audit, recorded in the job, and an external ``strace`` review bound to the job's freeze.

The audit hook sees what Python opens; native code is visible only to an outside trace of the
whole server (``strace -f -y -e trace=%file,%process,chdir,fchdir -o TRACE``). ``session``
records the server's pid and whether it ran under a tracer. ``attest`` reviews that trace with
the job's recorded deny roots and writes ``evaluation/external-audit.json`` and a gzip copy of
the trace beside it (both outside the frozen set). It refuses a job whose session was not traced
and a trace that is not of this job. The trace must show the recorded server process, a process
writing the job record, and every worker (a descendant of the server) writing its record and
exiting. A line that cannot be read or a path that cannot be resolved makes the review
``inconclusive``, which never counts as clean.

Everything the review uses besides the trace comes from the frozen job, read from the bytes
the freeze check hashed. That is the session, the worker records and audits, and the directory the
server started in (``provenance.cwd``; a job without one has no starting directory, so a
relative path that strace -y does not resolve stays unresolved). ``load`` takes nothing in
the stored record on trust. It reviews the kept trace against the frozen job again and
accepts the record only if that gives the same record.

Run it as ``python -m kintsugi.advisor.zeroshot.attest TRACE --job DIR``.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import io
import json
import os
import sys
import zlib
from pathlib import Path

from . import names

SCHEMA = "kintsugi.external-audit/2"
OUTPUT = Path("evaluation") / "external-audit.json"
TRACE = Path("evaluation") / "external-audit.trace.gz"  # the reviewed trace, kept for ``load``
MAX_TRACE = 2 << 30  # bytes of trace text; a larger one is refused, not held in memory
STATUSES = ("clean", "violations", "inconclusive")
COUNTS = ("violations", "metadata", "unresolved", "unparsed")


class AttestError(RuntimeError):
    """A trace that cannot be attested for the job."""


def tracer(status_path="/proc/self/status"):
    """``{"traced", "pid", "comm"}`` of this process's tracer (TracerPid), or unavailable."""
    try:
        fields = dict(
            line.split(":", 1) for line in Path(status_path).read_text().splitlines() if ":" in line
        )
        pid = int(fields["TracerPid"].strip())
    except (OSError, KeyError, ValueError) as error:
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
    comm = None
    if pid:
        try:
            comm = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            comm = None
    return {"status": "ok", "traced": bool(pid), "pid": pid or None, "comm": comm}


def session(guard, audit_file=None, status_path="/proc/self/status"):
    """The session's part of a job's file-read audit (``file_read_audit.session``) at job
    end. Its status is ``guarded`` only while ``guard`` is the one checking this process;
    otherwise it says what is missing."""
    from . import guard as guard_module
    from .provenance import DEVICE_MASKS

    traced = tracer(status_path)
    record = {
        "pid": os.getpid(),
        "device_masks": {name: os.environ.get(name) for name in DEVICE_MASKS},
        "tracer": traced,
        "external_trace": {
            "status": "pending" if traced.get("traced") else "not traced",
            "detail": (
                "review the trace with python -m kintsugi.advisor.zeroshot.attest"
                if traced.get("traced")
                else "native file access is unobserved; only the Python audit hook applies"
            ),
        },
    }
    if guard is None:
        return dict(record, status="no session guard", violations=None)
    if guard_module.active() is not guard:
        return dict(record, status="session guard not active", violations=None)
    return dict(
        record,
        status="guarded",
        audit_file=str(audit_file) if audit_file else None,
        violations=len(guard.violations),
        deny_roots=list(guard.denied),
        allowed_roots=list(guard.allowed),
    )


def _audits(root):
    """``{file name: audit}`` of every worker audit of the job that can be read."""
    found = {}
    for path in sorted((Path(root) / "audit").glob("*.json")):
        try:
            document = names.current("audit", json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
        if isinstance(document, dict):
            found[path.name] = document
    return found


def deny_roots(job, audits):
    """Every root denied to the job's synthesis, the session's and each worker audit's. ``job``
    is the job record under today's names, as ``names.current`` gives it, and ``audits`` holds
    the parsed worker audits by file name."""
    session = (job.get("file_read_audit") or {}).get("session") or {}
    roots = set(session.get("deny_roots") or [])
    for audit in audits.values():
        roots.update(audit.get("denied_roots") or [])
    return sorted(root for root in roots if isinstance(root, str) and root)


def denied_to_synthesis(path, root, job):
    """Whether the session's guard and every worker's guard, as recorded, refused ``path``, as
    ``(proven, detail)``. An allowed root inside a denied one wins, as it did while they ran.
    ``job`` is the job record under today's names, as ``names.current`` gives it."""
    from .guard import LibraryFree

    if job.get("shards") is not None:
        # Its libraries were built under the sessions of its shares, whose guards the job
        # does not hold, so what they were denied cannot be shown from it.
        return False, "the job was merged from shares, whose session guards it does not hold"
    recorded = (job.get("file_read_audit") or {}).get("session") or {}
    if recorded.get("status") != "guarded":
        return False, "the job records no session guard"
    audits = _audits(root)
    if not audits:
        return False, "the job has no worker audit"
    guards = [("the session", recorded.get("deny_roots"), recorded.get("allowed_roots"))]
    guards += [
        (f"the worker of {name}", audit.get("denied_roots"), audit.get("allowed_roots"))
        for name, audit in audits.items()
    ]
    for owner, denied, allowed in guards:
        if LibraryFree.recorded(denied, allowed or ()).reason(str(path)) is None:
            return False, f"{owner} was allowed to read it"
    return True, f"refused by the session guard and all {len(audits)} worker guards"


def _binding(review, recorded, records, audits, built, job_record):
    """Why the reviewed trace is not a trace of this job (empty if it is). ``records`` are the
    frozen worker records by relative name, of published and failed libraries alike; each
    names its audit, which holds the worker's pid, and the audits of its helper processes."""
    processes, watched = review["processes"], review["watched"]
    server = recorded.get("pid")
    problems = []
    if type(server) is not int or server not in processes:
        problems.append(f"the server process (pid {server}) is not in the trace")
    if not watched.get(job_record):
        problems.append("no traced process wrote the job record")

    def descends(pid, ancestor=server):
        seen = set()
        while pid is not None and pid not in seen:
            if pid == ancestor:
                return True
            seen.add(pid)
            pid = (processes.get(pid) or {}).get("parent")
        return False

    named = set()
    for path, record in sorted(records.items()):
        if not isinstance(record, dict):
            problems.append(f"the worker record {path} is not an object")
            continue
        name = f"{record.get('type')} {record.get('layout')}"
        audit = Path(str((record.get("file_read_audit") or {}).get("file"))).name
        named.add(audit)
        pid = (audits.get(audit) or {}).get("pid")
        if type(pid) is not int or pid not in processes:
            problems.append(f"the worker of {name} (pid {pid}) is not in the trace")
        elif pid not in watched.get(str(built / path), ()):
            problems.append(f"the worker of {name} (pid {pid}) is not seen writing its record")
        elif not descends(pid):
            problems.append(f"the worker of {name} (pid {pid}) does not descend from the server")
        elif pid != server and not processes[pid].get("exited"):
            problems.append(f"the trace ends before the worker of {name} (pid {pid}) exits")
        # The helpers the worker's frozen record lists. Native file access in one of them is
        # seen only if the trace followed it from the worker to its exit.
        own = record.get("file_read_audit")
        for helper in (own.get("helpers") or []) if isinstance(own, dict) else []:
            if not isinstance(helper, dict):
                continue
            file = Path(str((helper.get("audit") or {}).get("file"))).name
            named.add(file)
            child = (audits.get(file) or {}).get("pid")
            who = f"helper {helper.get('helper')} of {name} (pid {child})"
            if type(child) is not int or child not in processes:
                problems.append(f"{who} is not in the trace")
            elif child not in watched.get(str(built / "audit" / file), ()):
                problems.append(f"{who} is not seen writing its audit")
            elif not descends(child, pid):
                problems.append(f"{who} does not descend from its library's worker")
            elif not processes[child].get("exited"):
                problems.append(f"the trace ends before {who} exits")
    problems += [
        f"the worker audit {audit} belongs to no worker record"
        for audit in sorted(set(audits) - named)
    ]
    return problems


def _read(path):
    """The bytes of a trace file; a ``.gz`` one (the copy kept in a job) is decompressed.
    ValueError for more than ``MAX_TRACE`` bytes."""
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rb") as handle:
        data = handle.read(MAX_TRACE + 1)
    if len(data) > MAX_TRACE:
        raise ValueError(f"the trace holds more than {MAX_TRACE} bytes")
    return data


def _review(root, data):
    """The audit record of the trace ``data`` for the frozen job in ``root``, from the trace and
    the job's frozen evidence alone. AttestError if the job is not frozen, was not traced,
    records no deny roots, or the trace is not of this job."""
    from . import freeze
    from .guard import LibraryFree, audit_trace

    # The bytes the check hashed. Reading the files again could give other bytes.
    check, frozen = freeze.verified(root)
    if check["status"] != "verified":
        raise AttestError(f"the job's freeze is {check['status']}: {check.get('detail', '')}")
    try:
        job = names.current("job", json.loads(frozen[freeze.JOB]))
        workers = {
            name: names.current(
                "audit" if name.startswith("audit/") else "library", json.loads(found)
            )
            for name, found in frozen.items()
            if name != freeze.JOB
        }
    except (KeyError, ValueError) as error:
        raise AttestError(f"the frozen records cannot be read: {error}") from None
    if not isinstance(job, dict):
        raise AttestError("the frozen job record is not an object")
    if job.get("shards") is not None:
        raise AttestError(
            "the job's libraries were built by the processes of its shares: one trace of "
            "the process that merged them cannot show what they read"
        )
    audits = {
        Path(name).name: found
        for name, found in workers.items()
        if name.startswith("audit/") and isinstance(found, dict)
    }
    records = {name: found for name, found in workers.items() if Path(name).match("*/record_*")}
    recorded = (job.get("file_read_audit") or {}).get("session") or {}
    if (recorded.get("tracer") or {}).get("traced") is not True:
        raise AttestError(
            "the job's session did not run under a tracer: there is no trace of this job"
        )
    roots = deny_roots(job, audits)
    if not roots:
        raise AttestError("the job records no deny roots to check the trace against")
    allowed = [set(audit.get("allowed_roots") or []) for audit in audits.values()]
    # The trace names the directory the job was built in, even if the job has moved.
    built = Path(job["out_dir"]) if isinstance(job.get("out_dir"), str) else root
    job_record = str(built / freeze.JOB)
    started = (job.get("provenance") or {}).get("cwd")
    started = started if isinstance(started, str) and os.path.isabs(started) else None
    lines = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace").readlines()
    # What every worker could read (its own job, the pattern table) is not a violation.
    shared = set.intersection(*allowed) if allowed else set()
    rules = LibraryFree.recorded(roots, [str(built), *sorted(shared)])
    watch = [
        job_record,
        *(str(built / name) for name in records),
        *(str(built / "audit" / name) for name in audits),
    ]
    review = audit_trace(lines, rules, initial_cwd=started, watch=watch)
    if started and review["initial"] != recorded.get("pid"):
        # The trace starts in another process, whose directory the job does not record.
        started = None
        review = audit_trace(lines, rules, watch=watch)
    unbound = _binding(review, recorded, records, audits, built, job_record)
    if unbound:
        raise AttestError("the trace is not of this job: " + "; ".join(unbound[:8]))
    return {
        "schema": SCHEMA,
        "freeze_digest": check["digest"],
        "trace_sha256": hashlib.sha256(data).hexdigest(),
        "initial_cwd": started,
        "deny_roots": roots,
        "status": review["status"],
        "lines": review["lines"],
        "events": review["events"],
        "binding": {
            "server_pid": recorded.get("pid"),
            "tracer": recorded.get("tracer"),
            "processes": len(review["processes"]),
            "workers": len(records),
        },
        "violations": review["violations"][:200],
        "unresolved": review["unresolved"][:200],
        "unparsed": review["unparsed"][:200],
        "counts": {name: len(review[name]) for name in COUNTS},
        "limits": "covers what the trace saw: start it with the server (strace -f) and keep "
        "every process; it is not a sandbox",
    }


def attest(trace, job_dir):
    """Review an strace of the server against the frozen job's deny roots; write
    ``evaluation/external-audit.json`` bound to the freeze and keep the reviewed bytes beside
    it, where ``load`` reviews them again. AttestError as ``_review`` raises it, or if
    ``evaluation`` is a link, since nothing is written through one."""
    from ... import schema

    root = Path(job_dir).resolve()
    data = _read(trace)
    document = _review(root, data)
    directory = root / OUTPUT.parent
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve() != directory:
        raise AttestError(f"{OUTPUT.parent} is a link: the audit is not written through it")
    # One attestation at a time; each file is a new one that replaces the old, never a link's
    # target.
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        schema.atomic_write(root / TRACE, gzip.compress(data, compresslevel=6), overwrite=True)
        text = json.dumps(document, indent=1) + "\n"
        schema.atomic_write(root / OUTPUT, text.encode(), overwrite=True)
    finally:
        os.close(lock)
    return document


def _malformed(document):
    """Why a stored audit record is not one ``attest`` writes (None if it is well-formed)."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        return f"not a {SCHEMA} record"
    counts = document.get("counts")
    if document.get("status") not in STATUSES or not isinstance(counts, dict):
        return "no status or counts"
    if any(type(counts.get(name)) is not int or counts[name] < 0 for name in COUNTS):
        return "counts are missing"
    digest = document.get("trace_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return "no trace digest"
    if any(
        type(document.get(name)) is not int or document[name] <= 0 for name in ("lines", "events")
    ):
        return "no reviewed trace events"
    binding = document.get("binding")
    if not isinstance(binding, dict) or type(binding.get("server_pid")) is not int:
        return "not bound to the job's server process"
    start = document.get("initial_cwd")
    if start is not None and not (isinstance(start, str) and os.path.isabs(start)):
        return "the initial working directory is not an absolute path"
    expected = (
        "violations"
        if counts["violations"]
        else "inconclusive" if counts["unresolved"] or counts["unparsed"] else "clean"
    )
    if document["status"] != expected:
        return f"status {document['status']} contradicts its counts"
    return None


def _unreconciled(root, document):
    """Why a stored audit record is not the one another review of the kept trace against the
    frozen job gives (None if it is). The job's tracer, server pid, workers, deny roots and
    starting directory come from the frozen records; the status, counts and listed lines from
    the trace, which is parsed only if it has the digest the record names."""
    try:
        data = _read(root / TRACE)
        if hashlib.sha256(data).hexdigest() != document["trace_sha256"]:
            return "the kept trace is not the one the record names"
        derived = _review(root, data)
    except AttestError as error:
        return str(error)
    except (OSError, ValueError, EOFError, zlib.error) as error:
        return f"the kept trace cannot be reviewed: {type(error).__name__}: {error}"

    def exact(value):  # by type too, so 1 is not true and a null field is not a missing one
        return json.dumps(value, sort_keys=True)

    differing = sorted(
        name
        for name in derived.keys() | document.keys()
        if name not in derived
        or name not in document
        or exact(derived[name]) != exact(document[name])
    )
    if differing:
        return f"{', '.join(differing)}: not what the kept trace and the frozen job give"
    return None


def load(job_dir, digest):
    """The job's external audit if it is well-formed, bound to ``digest`` and what its kept
    trace and the frozen job give when reviewed again; else a status (``unavailable`` or
    ``refused``) saying why not."""
    from ... import schema

    root = Path(job_dir).resolve()
    path = root / OUTPUT
    if not path.exists():
        return {"status": "unavailable", "reason": "no external audit (attest the server's trace)"}
    try:
        document = schema.decode(path.read_bytes())  # no duplicate field to read two ways
    except (OSError, ValueError) as error:
        return {"status": "unavailable", "reason": f"unreadable external audit: {error}"}
    problem = _malformed(document)
    if problem:
        return {"status": "unavailable", "reason": f"malformed external audit: {problem}"}
    if document.get("freeze_digest") != digest:
        return {"status": "refused", "reason": "the external audit belongs to another freeze"}
    if not (root / TRACE).is_file():
        return {
            "status": "unavailable",
            "reason": f"the reviewed trace is not kept in the job ({TRACE}): attest it again",
        }
    problem = _unreconciled(root, document)
    if problem:
        return {"status": "refused", "reason": f"the external audit does not hold: {problem}"}
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.attest",
        description="Review an strace -f log of a server that reads no existing logic against a "
        "frozen job's deny roots and keep a gzip copy of it in the job. Exit 0 if clean, 1 on "
        "violations or an inconclusive trace, 2 if refused.",
    )
    parser.add_argument("trace", help="the strace -o file, as written or gzip (.gz)")
    parser.add_argument("--job", required=True, help="the frozen job directory")
    args = parser.parse_args(argv)
    try:
        document = attest(args.trace, args.job)
    except (AttestError, OSError, ValueError, EOFError, zlib.error) as error:
        print(f"attest: {error}", file=sys.stderr)
        return 2
    print(f"{document['status']}: {document['counts']}")
    return 0 if document["status"] == "clean" else 1


if __name__ == "__main__":
    sys.exit(main())
