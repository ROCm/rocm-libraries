# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Whether two finished zero-shot jobs are the same build.

No two builds of one request give the same bytes, because TensileLite's SolutionUIDs hold the time
and random bits, and the records hold times, process ids and CPU counts. ``view`` is what must
agree between two builds whatever their worker, helper, CPU and host counts were. It holds the job
record, every library record, the scope, the gate's form rows, the freeze record and every
published logic file. Each SolutionUID is replaced by its order of first appearance in the job's
planned library order, so which row names which kernel is compared, and only what ``RUN_DEPENDENT``
lists is normalized. Counters, stage names, provenance and everything else stay. ``digest`` is the
sha256 of a view and ``compare`` names what differs between two jobs.

A logic file is compared as text, line by line, once its SolutionUIDs are replaced. Nothing in it
is read as a number or a string, since TensileLite's loader and PyYAML read some scalars
differently.

The module compares what two verified freezes seal; it does not attest either job. It makes the
checks of ``freeze.verified`` itself, on bytes it reads once each, without following a link and
without waiting for the writer of a pipe, and compares those bytes, so what is compared is what was
verified. "Verified" here means that the freeze's rules hold for the bytes read through the pinned
descriptors. The rules cover the mark, the record's digest, the list, the sha256 of every sealed
file, and that no logic file or record is unsealed. The product's own check is ``freeze.verify``;
this module does not call it. A job must stand on a file system whose name lookups agree exactly
with the names its directories list, that is case-sensitive and without aliases of another kind,
such as those of a compatibility form. One whose directory is found to answer to a name that it
does not list is refused. The names asked are each fixed name of the job as it is written, and the
mark and the freeze record in another spelling (``_ASKED``). For two of those names the result of
the freeze's own check can then depend on the interpreter. A directory that has aliases only for
other names is not detected, and an undetected alias can still yield a digest or an identical
comparison. A job is viewed only if the freeze's rules hold and its rows, records, published files
and audits account for each other. That means one record and one sealed clean audit per row, one
per helper a record lists, no other audit, and the same SolutionUIDs in a library's record, logic
file and freeze entry. The audits' contents, ``evaluation/``, ``withdrawn-audit/`` and ``shards/``
are not part of a view. A job is read against the build directory its record states, wherever it is
read from. Nothing is written.

The guard policy of a job's session (the roots it allowed and denied, where it kept its audit, how
many roots it denied) is no result of the build. It names the job's own directory and what stood
beside it. It is not in a view or a digest. ``compare`` reports it apart, compared as recorded, so
two builds in two directories are identical and their guard policies differ.

Usage: ``python -m kintsugi.advisor.zeroshot.identity JOB_A [JOB_B] [--json]``. With two jobs it
exits 0 if they are identical and 1 if they differ; with one it prints its digest. It exits 2 for a
job that cannot be viewed, and for any other error.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from . import freeze, helpers, names

# The documents of a view, by the name each has in the job.
JOB, FROZEN, SCOPE, FORMS = freeze.JOB, freeze.RECORD, "scope.json", freeze.FORMS
LIBRARY, LOGIC = "*/record_*.json", "*.yaml"
ANY = "*"  # in a key path, any key or index
RUN, ABSENT, HERE = "<run-dependent>", "<absent>", "<job>"
NONFINITE = "<non-finite>"  # the key of a float that JSON cannot hold, as in {NONFINITE: "nan"}
MASKED, DROPPED, ORDINAL = "masked", "dropped", "order of first appearance"
TIMELESS = "time prefix removed, job path replaced"
TAIL = "only the checker's counts kept"
UNHELPED = "helper rows removed"
APART = "not in a view: compared apart, as recorded (guard policy)"
ROOTED, DERIVED = (
    "a generated path of the job, from the job",
    "checked against the rows, then masked",
)
DIAGNOSED = "job path, staging name and helper identity replaced"
LIMIT = 50  # differences ``compare`` lists
VERDICTS = ("checks_passed", "checks_failed")  # of a job that was frozen


class Rule(NamedTuple):
    """One thing a view normalizes, with the documents it is in, its key path there (``ANY``, or a
    tuple of keys for any of them), how, and why two builds of one request may differ in it."""

    where: tuple
    path: tuple
    how: str
    reason: str


_BUILT = (JOB, LIBRARY)
_PARSED = (JOB, LIBRARY, FROZEN, SCOPE, FORMS)  # the JSON documents
_ROWS = ("libraries", "mx_libraries")
_PUBLISHED = ("published", "mx_published")
_MEASURED = (
    "wall_s",
    "cpu_s",
    "thread_cpu_s",
    "children_cpu_s",
    "peak_rss_mb",
    "children_peak_rss_mb",
    "processes_started",
)
_SLOTS = ("cpus", "bound_by", "limits", "build_checks", "worker_memory_mb")
_HASHES = ("sha256", "record_sha256", "audit_sha256")
_SESSION = ("file_read_audit", "session")

RUN_DEPENDENT = (
    # Times, memory and processes. Stage names, their order, facts and counters stay.
    Rule(_BUILT, ("timing", "stages", ANY, _MEASURED), MASKED, "what a stage took"),
    Rule(_BUILT, ("timing", "total", _MEASURED), MASKED, "what the whole run took"),
    Rule(_BUILT, ("timing", "stages", ANY, "workers"), MASKED, "processes a stage may run at once"),
    Rule(_BUILT, ("timing", "cpus"), MASKED, "CPUs of the machine and of the process"),
    Rule(
        (JOB,),
        ("timing", "discovery"),
        MASKED,
        "what each discovery result cost the process that produced it: the results listed "
        "are those its process produced so far, also for earlier requests of a server",
    ),
    Rule(_BUILT, ("elapsed_s",), MASKED, "wall time"),
    Rule((JOB,), (_ROWS, ANY, "elapsed_s"), MASKED, "a library's wall time"),
    Rule((LIBRARY,), ("log", ANY), TIMELESS, "a progress line starts with its time"),
    Rule(
        (LIBRARY,),
        ("build_check", "tail"),
        TAIL,
        "which progress output and warnings are among the six output lines kept follows the "
        "load of the machine",
    ),
    Rule((JOB,), ("workers",), MASKED, "library processes the build ran at once"),
    Rule((JOB,), ("cpu_budget", _SLOTS), MASKED, "the CPU slots of the host and their bounds"),
    Rule((JOB,), ("shards",), DROPPED, "hosts and attempts of a multi-host build"),
    # The session and the workers as processes.
    Rule((JOB,), (*_SESSION, "pid"), MASKED, "the session's process id"),
    Rule((JOB,), (*_SESSION, "tracer", "pid"), MASKED, "its tracer's process id"),
    Rule((JOB, FROZEN), ("provenance", "cwd"), MASKED, "where the session's process started"),
    # The session's guard policy is no result of the build. It names the job's own directory
    # and what stood beside it. It is not in a view; ``compare`` reports it apart.
    Rule((JOB,), (*_SESSION, "deny_roots"), APART, "the roots the session's guard denied"),
    Rule((JOB,), (*_SESSION, "allowed_roots"), APART, "the roots the session's guard allowed"),
    Rule((JOB,), (*_SESSION, "audit_file"), APART, "where the session kept its audit"),
    Rule(
        (JOB, FROZEN),
        ("provenance", "server", "deny_roots"),
        APART,
        "how many roots the session denied",
    ),
    Rule((LIBRARY,), ("file_read_audit", "pid"), MASKED, "the worker's process id"),
    Rule(
        (LIBRARY,),
        ("file_read_audit", "distinct_paths"),
        MASKED,
        "files the worker opened: they follow its process layout",
    ),
    Rule(
        (LIBRARY,),
        ("file_read_audit",),
        UNHELPED,
        "how many helpers ran, and which one a failing call went to, is not part of the "
        "result; each listed one is checked clean first",
    ),
    # SolutionUIDs, and the hashes of files that hold them.
    Rule((LOGIC,), ("Solutions", ANY, "SolutionUID"), ORDINAL, "the time and random bits"),
    Rule((LIBRARY,), ("kernels", ANY, "solution_uid"), ORDINAL, "a SolutionUID"),
    Rule((FROZEN,), (_PUBLISHED, ANY, "solution_uids", ANY), ORDINAL, "a SolutionUID"),
    Rule((LIBRARY,), ("loader_check", "sha256"), MASKED, "of the logic file, which holds UIDs"),
    Rule(
        (JOB,),
        ("written",),
        MASKED,
        "sha256 of each record, audit and logic file: UIDs, times, pids; each name is checked",
    ),
    Rule((FROZEN,), ("records",), MASKED, "the same hashes, as sealed; each name is checked"),
    Rule((FROZEN,), (_PUBLISHED, ANY, _HASHES), MASKED, "of a logic file, its record and audit"),
    Rule((FROZEN,), ("job_record", "sha256"), MASKED, "of the job record, which holds times"),
    Rule((FROZEN,), ("list_digest",), MASKED, "of the list of logic file hashes"),
    Rule((FROZEN,), ("frozen_at",), MASKED, "when the job was frozen"),
    # Diagnostics, the only texts in which a path of the job is looked for.
    Rule((LIBRARY,), ("error",), DIAGNOSED, "an error names a check's directory or a helper"),
    Rule((LIBRARY,), ("loader_check", "detail"), DIAGNOSED, "the loader names the checked file"),
    Rule((JOB,), (_ROWS, ANY, "error"), DIAGNOSED, "a library's error, as its row repeats it"),
    Rule(
        (JOB,),
        ("detail",),
        DERIVED,
        "the rows' errors joined and cut at a length: where the cut falls follows the job's path",
    ),
    Rule(
        (JOB,), ("required_settings", "unmet", ANY, "failed"), DIAGNOSED, "a library's error again"
    ),
    # The paths a build writes of its own files. Any other text stays as recorded.
    Rule((JOB,), ("out_dir",), ROOTED, "where the job was built"),
    Rule((JOB,), (_ROWS, ANY, "logic_file"), ROOTED, "a library's file in the job"),
    Rule((JOB,), ("file_read_audit", "audit_dir"), ROOTED, "the job's audit directory"),
    Rule((LIBRARY,), ("logic_file",), ROOTED, "the library's file in the job"),
    Rule((LIBRARY,), ("file_read_audit", "file"), ROOTED, "the worker's audit in the job"),
)

_FINAL = (MASKED, DROPPED, ORDINAL, APART, TAIL, DIAGNOSED, TIMELESS, DERIVED, ROOTED)
(_LOGIC_UID,) = (rule for rule in RUN_DEPENDENT if LOGIC in rule.where)
_GONE = object()
# "    12.3s " before a worker's progress message; "-0.2s " if the clock was set back meanwhile
_STAMP = re.compile(r"\s*-?\d+(?:\.\d+)?s ")
_COUNT = re.compile(r"\s*(Total|Keep|Reject)\s+(\d+) solutions\s*\Z")  # the checker's summary
# tempfile's name of the directory, inside a library's directory, that a library is checked in
_STAGING = re.compile(re.escape(HERE) + r"(/[^/\s]+/\.staging-)[a-z0-9_]{8}(?![\w-])")
_HELPER = re.compile(r"\bhelper \d+ \(pid \d+\)")
# Around the job's path in a sentence. A boundary stands before it, and after it comes the rest
# of the path, up to the next boundary.
_BEFORE = r"""(?<![^\s'"(=:\[{,])"""
_REST = r"""((?:/[^\s'"),;:\]}]*)?)(?![^\s'"),;:\]}])"""
_OPEN = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
# Whether this platform can do what pinning a job needs, that is open below a directory descriptor
# without following a link, without waiting, and list a directory by its descriptor.
_PINS = (
    all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "fpathconf"))
    and os.open in os.supports_dir_fd
    and os.scandir in os.supports_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
)
_PLAIN = re.compile(r"[A-Za-z_][\w-]*\Z")
# Names asked of a job's directory, which may answer to none that it does not list. They are every
# fixed name that this module or the freeze's check looks up there, as it is written, and the mark
# and the freeze record in two other spellings each (a directory that ignores case for every name
# lists one of them at most). The freeze's check writes two of the fixed names out in a pattern;
# the others it looks up as this module does, and the scope it does not read.
_PATTERNED = ("audit", FORMS)
_LOOKED_UP = (freeze.MARK, FROZEN, freeze.LIST, JOB, SCOPE)
_FIXED = _PATTERNED + _LOOKED_UP
_RESPELLED = tuple(
    spelled for name in (freeze.MARK, FROZEN) for spelled in (name.swapcase(), name.capitalize())
)
_ASKED = _PATTERNED + _RESPELLED + _LOOKED_UP
_HELPER_ROWS = ("helpers", "helpers_expected")  # with them goes "helpers_failed", which names one


def _indexed():
    """``{(document, first key): rules}``."""
    index = {}
    for rule in RUN_DEPENDENT:
        heads = rule.path[:1]
        for head in heads[0] if heads and isinstance(heads[0], tuple) else heads:
            for where in rule.where:
                index.setdefault((where, head), []).append(rule)
    return index


_RULES = _indexed()


def _matches(path, pattern):
    """Whether ``path`` fits the start of ``pattern``, a rule's key path."""
    return all(
        want == ANY or (have in want if isinstance(want, tuple) else have == want)
        for have, want in zip(path, pattern)
    )


def _rule(kind, path):
    for rule in _RULES.get((kind, path[0]), ()):
        if len(rule.path) == len(path) and _matches(path, rule.path):
            return rule
    return None


def normalized():
    """``RUN_DEPENDENT`` as JSON rows of ``{"in", "path", "how", "reason"}``."""

    def text(part):
        return "|".join(part) if isinstance(part, tuple) else part

    return [
        {
            "in": list(rule.where),
            "path": ".".join(text(part) for part in rule.path),
            "how": rule.how,
            "reason": rule.reason,
        }
        for rule in RUN_DEPENDENT
    ]


def uid_key(uid):
    """A SolutionUID as TensileLite reads it, so that two spellings of one UID are one. That is
    the number, for an integer and for text its decoder accepts, else the text itself, which
    TensileLite would refuse and this module does not judge. Raises ValueError without the
    decoder."""
    if type(uid) is int:
        return uid
    try:
        from tensilelite.SolutionIdGen import decode_solution_uid
    except ImportError as error:
        raise ValueError(f"TensileLite's SolutionUID decoder cannot be imported: {error}") from None
    try:
        return decode_solution_uid(uid)
    except (TypeError, ValueError):
        return uid


class _Job:
    """What normalizing a job's documents needs, that is where the job stood when it was built, the
    sealed audits, and its SolutionUIDs in their order of first appearance."""

    def __init__(self, given, job, documents, hashes):
        recorded = job.get("out_dir")
        if not isinstance(recorded, str) or not os.path.isabs(recorded) or len(recorded) < 2:
            raise ValueError(f"{given}: the job record does not say where the job was built")
        # The root the job recorded is the one its sealed paths are read against, wherever the
        # job is read from. A copy or a link is found through it, and no other path is touched.
        self.recorded = recorded
        self._roots = re.compile(f"{_BEFORE}{re.escape(recorded)}{_REST}")
        self.job, self.documents, self.hashes = job, documents, hashes
        self.check = None  # the build check of the record being normalized
        self.order = {}
        self.audits = set()  # the sealed audits a record of the job accounts for
        self.name = None  # the document being normalized

    # --- SolutionUIDs --------------------------------------------------------------------------

    def add(self, uid, name):
        if not freeze.is_uid(uid):
            raise ValueError(f"{name}: {uid!r} is not a SolutionUID")
        self.order.setdefault(uid_key(uid), len(self.order))

    def ordinal(self, uid):
        if uid is None:
            return None
        try:
            return f"uid {self.order[uid_key(uid)]}"
        except (KeyError, TypeError):
            raise ValueError(
                f"{self.name}: SolutionUID {uid!r} is in no logic file or record of the job"
            ) from None

    # --- text ----------------------------------------------------------------------------------

    def _inside(self, path):
        """``path`` from the job if it is the recorded job directory or a path inside it that
        is spelled without ``.``, ``..`` or an empty component; else None."""
        if path == self.recorded:
            return HERE
        rest = path[len(self.recorded) + 1 :]
        if path.startswith(self.recorded + "/") and not {"", ".", ".."} & set(rest.split("/")):
            return f"{HERE}/{rest}"
        return None

    def rooted(self, path):
        """A path the build wrote of one of its own files, from the job; any other value, a
        path that only begins like the job's included, as it is recorded."""
        if not isinstance(path, str):
            return path
        if HERE in path:  # it would read like a path of the job
            raise ValueError(f"{self.name}: a path holds the placeholder {HERE!r}")
        return self._inside(path) or path

    def _local(self, found):
        """A path of the job in a sentence, from the job; as it is written if it is spelled
        with ``.``, ``..`` or an empty component, which may lead out of the job."""
        rest = found.group(1)
        parts = rest.split("/")[1:]
        plain = not {"", ".", ".."} & set(parts[:-1] if parts[-1:] == [""] else parts)
        return HERE + rest if plain else found.group(0)

    def embedded(self, text):
        """A diagnostic with the job's path replaced wherever it stands between path
        boundaries, the random name of a staging directory in it and a helper's identity."""
        if not isinstance(text, str):
            return text
        if HERE in text:
            raise ValueError(f"{self.name}: a text holds the placeholder {HERE!r}")
        text = self._roots.sub(self._local, text) if "/" in text else text
        return _HELPER.sub("a helper", _STAGING.sub(HERE + r"\1*", text))

    def timeless(self, line):
        found = _STAMP.match(line) if isinstance(line, str) else None
        return self.embedded(line[found.end() :] if found else line)

    def derived(self, detail):
        """The job's ``detail`` masked, once it is what ``build_all`` joins from its rows."""
        rows = [*(self.job.get(_ROWS[0]) or []), *(self.job.get(_ROWS[1]) or [])]
        failed = [
            f"{_named(_library(row, row=True))}: {row['error']}" for row in rows if row["error"]
        ]
        if detail != "; ".join(failed)[:2000]:
            raise ValueError(f"{self.name}: its detail is not the errors of its rows")
        return RUN

    def tail(self, lines):
        """Of the lines kept of a build check's output, only the checker's counts, in a fixed
        order, as ``{"Total", "Keep", "Reject"}``. A count is the number on its line among the
        kept ones; where they do not hold that line, it is the count the check recorded (for
        ``Total`` their sum, as the checker prints it). Every other line is left out, which
        covers progress output in any format, warnings and blank lines."""
        if not isinstance(lines, list):
            return lines
        check = self.check if isinstance(self.check, dict) else {}
        keep, reject = (
            check.get(name) if type(check.get(name)) is int else None for name in ("keep", "reject")
        )
        counts = {"Keep": keep, "Reject": reject}
        counts["Total"] = None if keep is None or reject is None else keep + reject
        for line in lines:
            said = _COUNT.match(line) if isinstance(line, str) else None
            if said:
                counts[said[1]] = int(said[2])
        return {name: counts[name] for name in ("Total", "Keep", "Reject")}

    # --- audits --------------------------------------------------------------------------------

    def audited(self, record):
        """The name of the audit a library record names, once it is checked to be sealed, clean,
        under the job's ``audit/`` and of the record's own worker."""
        audit = record.get("file_read_audit")
        audit = audit if isinstance(audit, dict) else {}
        name = f"audit/{Path(str(audit.get('file'))).name}"
        sealed = self.documents.get(name)
        if (
            audit.get("file") != f"{self.recorded}/{name}"
            or audit.get("clean") is not True
            or audit.get("violations") != 0
            or not _clean(sealed)
            or type(audit.get("pid")) is not int
            or sealed.get("pid") != audit["pid"]
            or name in self.audits
        ):
            raise ValueError(f"{self.name}: its file-read audit is not sealed, clean and its own")
        self.audits.add(name)
        return name

    def unhelped(self, audit):
        """A ``file_read_audit`` without its helper rows, once each is accounted for by a
        sealed audit, by the rule of ``helpers.unaccounted`` on the bytes the freeze hashed."""
        if not isinstance(audit, dict):
            return audit
        if set(audit) & set(_HELPER_ROWS):
            rows, expected = audit.get("helpers"), audit.get("helpers_expected")
            if type(expected) is not int or not isinstance(rows, list) or len(rows) != expected:
                raise ValueError(f"{self.name}: the helpers listed are not the helpers expected")
            owner = Path(str(audit.get("file"))).name
            for index, row in enumerate(rows, 1):
                name = f"audit/{helpers.audit_path(owner, index).name}"
                why = self._helper(row, index, name)
                if why or name in self.audits:
                    raise ValueError(f"{self.name}: helper {index} {why or 'shares an audit'}")
                self.audits.add(name)
        gone = (*_HELPER_ROWS, "helpers_failed")
        return {key: value for key, value in audit.items() if key not in gone}

    def _helper(self, row, index, name):
        """Why a helper row is not accounted for by the sealed audit ``name``, or None."""
        if not isinstance(row, dict) or row.get("helper") != index:
            return "is not listed"
        if row.get("exit") != 0:
            return f"exited with {row.get('exit')}"
        summary = row.get("audit")
        if not isinstance(summary, dict) or summary.get("file") != f"{self.recorded}/{name}":
            return "recorded no audit of its own"
        if summary.get("clean") is not True or summary.get("violations") != 0:
            return "reported an audit that is not clean"
        sealed = self.documents.get(name)
        if not _clean(sealed):
            return "has no sealed, clean audit"
        if type(row.get("pid")) is not int or sealed.get("pid") != row["pid"]:
            return "has the audit of another process"
        if summary.get("sha256") != self.hashes[name]:
            return "reported another audit than the sealed one"
        return None

    # --- the walk ------------------------------------------------------------------------------

    def normalize(self, name, kind, document):
        self.name = name
        self.check = document.get("build_check") if isinstance(document, dict) else None
        return self._walk(document, kind, ())

    def _walk(self, value, kind, path):
        rule = _rule(kind, path) if path else None
        if rule is not None:
            value = _HOW[rule.how](self, value)
            if rule.how in _FINAL:
                return value
        if isinstance(value, dict):
            found = {}
            for key, item in value.items():
                item = self._walk(item, kind, (*path, key))
                if item is not _GONE:
                    found[key] = item
            return found
        if isinstance(value, list):
            return [self._walk(item, kind, (*path, index)) for index, item in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            return {NONFINITE: repr(value)}  # a view is valid JSON
        return value

    def lines(self, name, data, uids):
        """The text of a logic file, line by line, with the SolutionUID of each solution
        (``uids``, as the freeze reads them, in file order) replaced by its ordinal.

        Raises ValueError unless every solution is a mapping that holds its UID once, as one
        plain or quoted scalar on one line right after its key. Nothing else of the text is
        replaced, and a UID that comes from an alias, a merge or a second key is no solution's
        own."""
        import yaml

        self.name = name
        top, _, key = _LOGIC_UID.path
        try:
            text = data.decode("utf-8")
            node = yaml.compose(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            lists = _pairs(node, top, yaml)
            if len(lists) != 1 or not isinstance(lists[0][1], yaml.SequenceNode):
                raise ValueError(f"not one {top} list")
            listed = lists[0][1]
            if len(listed.value) != len(uids):
                raise ValueError(
                    f"{len(listed.value)} solutions where the freeze reads {len(uids)}"
                )
            # An alias stands for a node that is written elsewhere. The list after its key
            # and every solution inside the list, in order, are written where they are read.
            pieces, done, last = [], 0, listed.start_mark.index  # text spliced; mapping ended
            if last < lists[0][0].end_mark.index:
                raise ValueError(f"the {top} list is an alias")
            for solution, uid in zip(listed.value, uids):
                held = _pairs(solution, key, yaml)
                if len(held) != 1 or not isinstance(held[0][1], yaml.ScalarNode):
                    raise ValueError(f"a solution that does not hold one {key} of its own")
                after, start = held[0][0].end_mark.index, held[0][1].start_mark.index
                end = held[0][1].end_mark.index
                spelled = (
                    (str(uid), f"'{uid}'", f'"{uid}"') if isinstance(uid, str) else (str(uid),)
                )
                inside = last <= solution.start_mark.index <= after <= start
                if not inside or solution.end_mark.index > listed.end_mark.index:
                    raise ValueError(f"the solution of {key} {uid!r} is an alias")
                if text[after:start].strip() != ":" or text[start:end] not in spelled:
                    raise ValueError(f"{text[start:end]!r} is not the {key} {uid!r} alone")
                pieces += [text[done:start], self.ordinal(uid)]
                done, last = end, max(end, solution.end_mark.index)
        except (yaml.YAMLError, UnicodeDecodeError) as error:
            raise ValueError(f"{name}: not a logic file: {error}") from None
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        return "".join([*pieces, text[done:]]).split("\n")


_HOW = {
    MASKED: lambda job, value: RUN,
    DROPPED: lambda job, value: _GONE,
    APART: lambda job, value: _GONE,
    ORDINAL: _Job.ordinal,
    TIMELESS: _Job.timeless,
    TAIL: _Job.tail,
    UNHELPED: _Job.unhelped,
    DIAGNOSED: _Job.embedded,
    DERIVED: _Job.derived,
    ROOTED: _Job.rooted,
}


def _pairs(node, name, yaml):
    """``[(key node, value node)]`` of the key ``name`` in a composed YAML mapping."""
    if not isinstance(node, yaml.MappingNode):
        return []
    scalar = yaml.ScalarNode
    return [pair for pair in node.value if isinstance(pair[0], scalar) and pair[0].value == name]


def _clean(audit):
    """Whether a sealed audit file records a guard that saw no violation."""
    return (
        isinstance(audit, dict)
        and audit.get("clean") is True
        and audit.get("violations") in ([], 0)
    )


def _unique(pairs):
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a key is given twice")
    return found


def _json(name, data):
    try:
        return json.loads(data, object_pairs_hook=_unique)
    except ValueError as error:
        raise ValueError(f"{name}: not JSON a build writes: {error}") from None


def _solution_uids(name, data):
    """The SolutionUIDs of a logic file's bytes, by the freeze's own reader."""
    import yaml

    try:
        return freeze._solutions_in(data)
    except (yaml.YAMLError, ValueError) as error:
        raise ValueError(f"{name}: not a logic file: {error}") from None


def _library(document, row=False):
    """``(type, layout, MX case or None)`` of a library record, or of a job row."""
    if row:
        case = document.get("mx")
    else:
        case = (document.get("mx") or {}).get("case") if document.get("mx_library") else None
    return document.get("type"), document.get("layout"), case


def _named(key):
    return key[2] or f"{key[0]} {key[1]}"


def _is_record(name):
    """Whether ``name`` is a library record's, ``<library directory>/record_<tag>.json``."""
    directory, _, base = name.partition("/")
    return directory != "audit" and base.startswith("record_") and base.endswith(".json")


def _is_logic(name):
    return Path(name).suffix in freeze.LOGIC


def _plain(name):
    """Whether ``name`` is the one way to write a relative path to a place inside a job."""
    parts = PurePosixPath(name).parts if isinstance(name, str) and "\0" not in name else ()
    return bool(parts) and "/".join(parts) == name and not {".", "..", "/"} & set(parts)


class _Tree:
    """A pinned job directory. It holds one descriptor of the directory the job was when the view
    began, and one of each directory below it that is listed or read from, opened once, from its
    parent's without following a link, and kept while it is needed. Every name is looked up, and
    every byte read, through these descriptors; a link is never looked through, not even to see
    what it leads to.

    This establishes that every byte that is compared was read below the pinned root, and that a
    directory is one directory for the whole view. It is opened once, and what is listed in it and
    what is read from it come through that one descriptor. The directories are opened one after
    another, so a job that someone changes while it is read can give a verified collection of bytes
    that never stood there together. A view is of a job at rest. At its peak the reader holds one
    descriptor for the job; one for each directory that holds a listed logic file and for each
    directory above it, until it has been listed; one for each top directory that holds a record or
    an audit, from its listing on; one for each directory on the way down in which something is
    left to examine; and two more, for the directory it lists and for the listing or the file it
    reads. A job with more of these than the process may hold descriptors is refused.

    The reader needs a procfs with ``/proc/thread-self``. How the kernel spells the pinned
    directory is read there, and a job is refused where it cannot be read.

    The reader never waits for the writer of a pipe. It asks the kernel for every name, so
    a file system that does not answer makes it wait like any other program."""

    def __init__(self, path):
        if not _PINS:
            raise ValueError("this platform cannot open below a directory without following links")
        # The one walk of the name as it is given. A link given as the job is followed here.
        self.fds = {(): os.open(os.fspath(path), os.O_RDONLY | os.O_DIRECTORY)}
        self.top = None  # the entries of the job's directory, once they are listed
        try:
            # How the kernel spells the directory that was opened. No path is walked for it.
            # The freeze check opens each file by its path below this one, so a path it cannot
            # spell is a file it cannot verify, and this reader does not accept more than it.
            # (This thread's table is read, since a thread may have one of its own.)
            self.root = os.readlink(f"/proc/thread-self/fd/{self.fds[()]}")
            self.prefix = len(os.fsencode(self.root)) + 1
            try:
                limit = os.fpathconf(self.fds[()], "PC_PATH_MAX")
            except (OSError, ValueError):
                limit = 0
            self.limit = limit if limit > 0 else 4096
        except BaseException:
            os.close(self.fds.pop(()))
            raise

    def close(self, failed=False):
        """Close every descriptor, whatever one of them says. The first error is raised
        afterwards, unless the view has ``failed`` already and its own error is on its way."""
        fds, self.fds, first = self.fds, {}, None
        for fd in fds.values():
            try:
                os.close(fd)
            except OSError as error:
                first = first or error
        if first is not None and not failed:
            raise first

    def release(self, parts):
        """Close the descriptor of a directory that nothing more is read from."""
        fd = self.fds.pop(tuple(parts), None)
        if fd is not None:
            os.close(fd)

    def spelled(self, name):
        """Raise ValueError unless the freeze check could spell the path of ``name`` below the
        job's directory. It reaches every file, and asks about every candidate for a logic
        file, by that path."""
        if self.prefix + len(os.fsencode(name)) >= self.limit:
            raise ValueError(
                f"{name}: with the job's directory its path is longer than a path may be "
                f"({self.limit} bytes), so the freeze check cannot reach it"
            )

    def directory(self, parts):
        """The descriptor of the directory ``parts`` below the root. It is opened from the
        nearest directory above it that is open, level by level and without following a
        link. Every level is the tree's from its open on, also one that is only on the way.
        It is listed later through the same descriptor, not opened again, and whatever
        fails next, ``close`` closes it."""
        parts = tuple(parts)
        known = len(parts)
        while known and parts[:known] not in self.fds:
            known -= 1
        for depth in range(known, len(parts)):
            try:
                self.fds[parts[: depth + 1]] = os.open(
                    parts[depth], os.O_RDONLY | _DIRECTORY, dir_fd=self.fds[parts[:depth]]
                )
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):  # a link, or no directory
                    name = "/".join(parts[: depth + 1])
                    raise ValueError(f"{name} is not a directory of the job") from None
                raise
        return self.fds[parts]

    def inventory(self):
        """The entries of the job's directory itself, listed once, so what is asked about its
        names and what is found in it are said of one listing."""
        if self.top is None:
            self.top = self.entries()
        return self.top

    def entries(self, parts=()):
        """``{name: "file" | "directory" | "link" | "other"}`` of a directory, no link followed.
        ValueError for a name whose kind cannot be told."""
        found = {}
        with os.scandir(self.directory(parts)) as listing:
            for entry in listing:
                try:
                    if entry.is_symlink():
                        found[entry.name] = "link"
                    elif entry.is_dir(follow_symlinks=False):
                        found[entry.name] = "directory"
                    else:
                        regular = entry.is_file(follow_symlinks=False)
                        found[entry.name] = "file" if regular else "other"
                except OSError as error:
                    name = "/".join((*parts, entry.name))
                    raise ValueError(f"{name}: it cannot be examined ({error.strerror})") from None
        return found

    def kind(self, parts, name):
        """What ``name`` in the directory ``parts`` is, asked of the directory's descriptor
        without following a link, one of "file", "directory", "link" or "other". Raises OSError
        where it cannot be examined."""
        mode = os.stat(name, dir_fd=self.directory(parts), follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            return "link"
        return "directory" if stat.S_ISDIR(mode) else "file" if stat.S_ISREG(mode) else "other"

    def read(self, name):
        """The bytes of the regular file ``name`` (a relative path), opened from its
        directory's descriptor without following a link and without waiting for the writer
        of a pipe; ValueError for anything else."""
        parts = name.split("/")
        self.spelled(name)
        try:
            fd = os.open(parts[-1], os.O_RDONLY | _OPEN, dir_fd=self.directory(parts[:-1]))
        except OSError as error:
            if error.errno == errno.ELOOP:  # a link in place of the file
                raise ValueError(f"{name} is not a regular file") from None
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{name} is not a regular file")
            chunks = []
            while True:
                chunks.append(os.read(fd, 1 << 20))
                if not chunks[-1]:
                    return b"".join(chunks)
        finally:
            os.close(fd)


def _read(tree, name):
    """The bytes of the file ``name`` of a pinned job. Every read of the module is made here."""
    return tree.read(name)


def _names(tree, skipped, transport):
    """``(logic files, records)`` of a pinned job by name, as the freeze finds them. The logic
    files are every file with a logic suffix outside the top directories ``skipped`` and
    ``.staging-*``, a link with such a name included. The records are
    ``<directory>/record_*.json``, ``audit/*.json`` and the form rows outside the top directories
    ``transport``.

    The freeze's check finds a name in one of two ways. A pattern is matched against the
    names a directory lists, as they are spelled there. A name the check writes out in a
    pattern (the ``audit`` directory, the form rows) is looked up under one interpreter
    and matched like a pattern under another. This module views a job only where the two
    are one question (``_spelled_as_listed``); here the form rows are looked up from the
    pinned directory's descriptor without following a link, and ``audit`` is the top
    directory that is listed by that name.

    That check lists every directory of the job by its path, those it leaves out afterwards too,
    and asks about every name with a logic suffix by its path. Raises ValueError, with the name,
    for a directory or such a name whose path that check could not spell, for such a name that
    cannot be examined, for a link at the top of the job, and for a record's name that is a link or
    anything else than a regular file. A link is never looked through, not even to see what it
    leads to. What a name stands for is asked of its directory's descriptor, without following.

    The names are examined in sorted order, a directory when its name is met, without recursion, so
    the first refusal is the first in that order. A directory is closed before the last thing in it
    that needs it is entered, unless it is a top directory that holds a record or an audit. Those
    are read later, through the descriptor it was listed through."""
    logic, records, kept = [], set(), set()

    def candidate(parts, name):
        relative = "/".join((*parts, name))
        tree.spelled(relative)  # before it matters what it is
        try:
            kind = tree.kind(parts, name)
        except OSError as error:
            raise ValueError(f"{relative}: it cannot be examined ({error.strerror})") from None
        if kind in ("file", "link"):
            logic.append(relative)

    def record(directory, name):
        """Take a record's or an audit's name. It is refused at once unless it is a regular
        file, so that its directory is not kept for it."""
        try:
            kind = tree.kind((directory,), name)
        except OSError as error:
            raise ValueError(
                f"{directory}/{name}: it cannot be examined ({error.strerror})"
            ) from None
        if kind == "link":
            raise ValueError(f"{directory}/{name}: a symbolic link, not a file a worker wrote")
        if kind != "file":
            raise ValueError(f"{directory}/{name} is not a regular file")
        records.add(f"{directory}/{name}")
        kept.add((directory,))

    def shaped(parts, name):
        """Whether a name in a top directory is a record's, or in ``audit`` an audit's."""
        wanted = name.startswith("record_") or parts[0] == "audit"
        return len(parts) == 1 and wanted and name.endswith(".json")

    def search(top, searched, sealed):
        """Search the top directory ``top`` and everything below it. With ``searched`` logic
        files are looked for, and with ``sealed`` its records are (not in the transport of a
        job)."""

        def listed(parts):
            entries = sorted(tree.entries(parts).items())
            needs = [
                index
                for index, (name, kind) in enumerate(entries)
                if kind == "directory"
                or (searched and Path(name).suffix in freeze.LOGIC)
                or (sealed and shaped(parts, name))
            ]
            return [parts, entries, 0, needs[-1] if needs else -1]

        tree.spelled(top)
        frames = [listed((top,))]
        while frames:
            parts, entries, index, last = frames[-1]
            if index == len(entries):
                if parts not in kept:
                    tree.release(parts)
                frames.pop()
                continue
            name, kind = entries[index]
            frames[-1][2] = index + 1
            if sealed and shaped(parts, name):
                record(parts[0], name)
            if searched and Path(name).suffix in freeze.LOGIC:
                candidate(parts, name)
            if kind == "directory":
                inner = (*parts, name)
                tree.spelled("/".join(inner))  # before it is opened
                tree.directory(inner)  # from this directory, while it is open
                if index >= last and parts not in kept:
                    tree.release(parts)  # nothing more in it is asked about
                    frames.pop()
                frames.append(listed(inner))

    for name, kind in sorted(tree.inventory().items()):
        searched = not (name in skipped or name.startswith(".staging-"))
        if searched and Path(name).suffix in freeze.LOGIC:
            candidate((), name)
        if name in transport:
            if kind == "directory":  # listed by the freeze's check as well, then left out
                search(name, False, False)
            continue
        if kind == "link":
            what = "file a worker wrote" if name == FORMS else "file or directory of the job"
            raise ValueError(f"{name}: a symbolic link, not a {what}")
        if kind == "directory":
            search(name, searched, True)

    def looked_up(name):
        """What the name ``name`` at the top of the job stands for, None if nothing answers."""
        try:
            return tree.kind((), name)
        except FileNotFoundError:
            return None

    # The form rows, a name the freeze's check writes out, are looked up as it is written.
    forms = looked_up(FORMS)
    if forms == "link":
        raise ValueError(f"{FORMS}: a symbolic link, not a file a worker wrote")
    if forms is not None:
        records.add(FORMS)
    return sorted(logic), sorted(records)


def _verified(tree):
    """``(check, files, logic files, freeze record)`` of the pinned job ``tree``. The rules of the
    freeze are applied here to bytes that are read once each, through descriptors below the pinned
    root, without following a link and without waiting for a pipe's writer (``_Tree``), and kept,
    so that what a view compares is what was verified. ``check`` holds this reader's status
    ("verified", "not frozen" or "mismatch") and its detail, worded as the freeze words the same
    finding where it has one, and of a verified job the digest, the verdict and the published
    entries. ``files`` holds the bytes of the job record and of every record, audit and form-rows
    file by name. The logic files are apart."""
    root = tree.root
    nothing = ({}, {}, None)

    def mismatch(detail):
        return ({"status": "mismatch", "dir": str(root), "detail": detail}, *nothing)

    def read(name):
        try:
            return _read(tree, name)
        except FileNotFoundError:
            return None

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    files, logic = {}, {}
    try:
        mark = read(freeze.MARK)
        if mark is None:
            status = {"status": "not frozen", "dir": str(root)}
            return ({**status, "detail": f"no {freeze.MARK} in {root}"}, *nothing)
        # As the freeze reads it, with ``Path.read_text`` and its defaults, then ``strip``.
        with io.TextIOWrapper(io.BytesIO(mark), encoding=io.text_encoding(None)) as text:
            digest = text.read().strip()
        sealed = read(FROZEN)
        if sealed is None or sha(sealed) != digest:
            return mismatch(f"{FROZEN} does not match {freeze.MARK}")
        document = json.loads(sealed)
        if document.get("schema") != freeze.SCHEMA:
            return mismatch(f"unknown freeze schema {document.get('schema')!r}")
        listing = _read(tree, freeze.LIST)
        if sha(listing) != document["list_digest"]:
            return mismatch(f"{freeze.LIST} does not match its recorded digest")
        listed = {}
        for line in listing.decode().splitlines():
            digest_of, name = line.split("  ", 1)
            listed[name] = digest_of
        for name, wanted in sorted(listed.items()):
            if not _plain(name):
                return mismatch(f"{name!r} is not a file of the job")
            logic[name] = read(name)
            if logic[name] is None:
                return mismatch(f"{name}: missing")
            if sha(logic[name]) != wanted:
                return mismatch(f"{name}: content changed")
        job = document["job_record"]
        if job["file"] != JOB:  # the one name this module takes for a job record
            return mismatch(f"the freeze does not seal {JOB} as its job record")
        files[JOB] = _read(tree, JOB)
        if sha(files[JOB]) != job["sha256"]:
            return mismatch(f"{JOB}: content changed")
        # A job built by several hosts holds their transport; a freeze that knows of such
        # jobs leaves it out, and so does this check where that freeze is the tree's.
        record = json.loads(files[JOB])
        sharded = isinstance(record, dict) and record.get("shards") is not None
        skipped = freeze.unfrozen(sharded) if hasattr(freeze, "unfrozen") else freeze.UNFROZEN
        found, names = _names(tree, skipped, skipped[len(freeze.UNFROZEN) :])
        added = sorted(set(found) - set(listed))
        if added:
            return mismatch(f"{added[0]}: not in the frozen list")
        for name, wanted in sorted(document["records"].items()):
            if name not in names:
                return mismatch(f"{name}: missing")
            files[name] = _read(tree, name)
            if sha(files[name]) != wanted:
                return mismatch(f"{name}: content changed")
        extra = sorted(set(names) - set(document["records"]))
        if extra:
            return mismatch(f"{extra[0]}: not in the frozen records")
        published, mx_published = document["published"], document.get("mx_published") or []
        if {item["file"]: item["sha256"] for item in published + mx_published} != listed:
            return mismatch("the published libraries are not the frozen list")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return mismatch(f"{type(error).__name__}: {error}")
    check = {
        "status": "verified",
        "dir": str(root),
        "digest": digest,
        "verdict": document.get("verdict"),
        "published": published,
        "mx_published": mx_published,
    }
    return check, files, logic, sealed


def view(job_dir):
    """The canonical view of the finished job in ``job_dir``, as ``{name in the job: document}``, a
    JSON document as its values and a logic file as its lines.

    Raises ValueError, with the reason, for a job this module cannot vouch for. That is a directory
    without a job record; a file of the job that is a pipe, a link or anything else than a regular
    file; a freeze that does not verify; a file that cannot be parsed; a job record without its
    build directory or the verdict the freeze sealed; a ``scope.json`` or form rows that are not
    the sealed ones; rows, records and published files that are not one to one; an audit that is
    not sealed, clean and of the worker or helper a record lists, or that no record lists; and a
    library whose record, logic file and freeze entry do not hold the same SolutionUIDs, each once.
    """
    return _viewed(job_dir)[0]


def guard_policy(job_dir):
    """The guard policy the session of the job in ``job_dir`` recorded, as recorded. It is
    ``{record: {key path: value}}`` for what ``RUN_DEPENDENT`` lists as compared apart, in
    the job record and the freeze record. Raises ValueError as ``view`` does."""
    return _viewed(job_dir)[1]


def frozen_view(job_dir):
    """``(view, freeze digest)`` of the job in ``job_dir`` from one read, that is its ``view``
    and the digest of the freeze the bytes of that view verified under (the job's mark). A
    caller that kept the digest a build issued knows by it that the view is that build's.
    Raises ValueError as ``view`` does."""
    found = _frozen(job_dir)
    return found[0], found[2]


def _spelled_as_listed(tree, given):
    """Raise ValueError if the pinned directory answers to a name that it does not list, as one
    with case-insensitive lookups does. The freeze's own check finds the names it writes out in a
    pattern (``audit``, the form rows) by a lookup under one interpreter and among the listed
    spellings under another. Where one of them answers without being listed, the result of that
    check can therefore depend on the interpreter (an unsealed ``Coverage-forms.json`` is a record
    too many for one and of no concern to the other), and this module gives no answer. The names
    asked are ``_ASKED``. In a directory that passes, every fixed name of a job answers only if it
    is listed, so looking it up and finding it in the listing are one question. Other names are not
    asked.

    The refusal says which name answered and what is required, which is lookups that agree exactly
    with the listed spellings. How the directory comes to answer is not known here. The case the
    requirement guards against follows as an example. It is a job that spells a pattern name
    another way in a directory that ignores case, where the freeze's own check can differ between
    interpreters."""
    listed = tree.inventory()
    for name in _ASKED:
        if name in listed:
            continue
        try:
            tree.kind((), name)
        except FileNotFoundError:
            continue
        patterned = " or ".join(repr(written) for written in _PATTERNED)
        raise ValueError(
            f"{given}: {name!r} answers without being listed, so the job is refused: lookups "
            "must agree exactly with the listed spellings. How this directory comes to answer "
            "otherwise is not known to the tool; case folding and compatibility normalization "
            f"are two ways. The requirement guards against this case: a job spells {patterned}, "
            "which the freeze's check writes out in a pattern and finds by a lookup under one "
            "interpreter and only in the listing under another, another way; its directory "
            "answers to names it does not list (case-insensitive lookups); the freeze's own "
            "check differs between interpreters there, so this job is not compared"
        )


def _viewed(job_dir):
    """``(view, guard policy)`` of the job in ``job_dir``."""
    return _frozen(job_dir)[:2]


def _frozen(job_dir):
    """``(view, guard policy, freeze digest)`` of the job in ``job_dir``, from one read."""
    given = Path(job_dir)
    try:
        # Pinned first, by the one open of the name as it is given. No path is walked before
        # or after it, and a link that leads elsewhere afterwards, or a directory exchanged
        # for another, changes nothing of what is read.
        tree, failed = _Tree(job_dir), True
        try:
            _spelled_as_listed(tree, given)
            try:
                present = tree.kind((), JOB) == "file"
            except FileNotFoundError:
                present = False
            if not present:
                raise ValueError(f"{given} has no {JOB}")
            found = _view(given, tree)
            failed = False
            return found
        finally:
            tree.close(failed)
    except (
        OSError,
        LookupError,
        TypeError,
        AttributeError,
        RecursionError,
        NotImplementedError,
    ) as error:
        # A file that cannot be read, or a record of another shape, is never a comparison.
        raise ValueError(f"{given}: {type(error).__name__}: {error}") from None


def _current(name, document):
    """``document``, the file ``name`` of a job, under the current names (``names.current``).
    Two builds are compared by what they recorded, not by the names it was written with."""
    if name == JOB:
        return names.current("job", document)
    if name == FROZEN:
        return names.current("freeze", document)
    if name == SCOPE:  # the scope a job record holds, as the build wrote it apart
        return names.current("job", {"scope": document})["scope"]
    if _is_record(name):
        return names.current("library", document)
    return names.current("audit", document) if name.startswith("audit/") else document


def _view(given, tree):
    check, files, logic_files, sealed = _verified(tree)
    if check["status"] != "verified":
        why = check.get("detail") or check["status"]
        raise ValueError(f"{given}: the freeze does not verify: {why}")
    documents = {name: _current(name, _json(name, data)) for name, data in files.items()}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    job, frozen = documents[JOB], _current(FROZEN, _json(FROZEN, sealed))
    records = {name: found for name, found in documents.items() if _is_record(name)}
    if not isinstance(job, dict) or not all(isinstance(r, dict) for r in records.values()):
        raise ValueError(f"{given}: a record that is not a JSON object")
    verdict = job.get("verdict")
    if (verdict or {}).get("status") not in VERDICTS or frozen.get("verdict") != verdict:
        raise ValueError(f"{given}: the job record does not hold the verdict the freeze sealed")
    # The one file of a view that the freeze does not seal. It must be the sealed scope.
    scope = _current(SCOPE, _json(SCOPE, _read(tree, SCOPE)))
    if not _equal(scope, job.get("scope")) or not _equal(scope, frozen.get("scope")):
        raise ValueError(f"{given}: {SCOPE} is not the scope the job and its freeze hold")
    forms = (job.get("coverage") or {}).get("variants") or {}
    if (FORMS in files or "rows_file" in forms or "rows_sha256" in forms) and (
        FORMS not in files
        or forms.get("rows_file") != FORMS
        or forms.get("rows_sha256") != hashes[FORMS]
    ):
        raise ValueError(f"{given}: {FORMS} is not the form rows the gate recorded")
    context = _Job(given, job, documents, hashes)
    # One record per row, in the planned order of the job's rows.
    by_library = {}
    for name, record in sorted(records.items()):
        if by_library.setdefault(_library(record), name) != name:
            raise ValueError(f"{name}: a second record of {_named(_library(record))}")
    planned, wrote = [], {group: set() for group in _ROWS}
    for group in _ROWS:
        for row in job.get(group) or []:
            key = _library(row, row=True)
            if key not in by_library:
                raise ValueError(f"{given}: no record, or two rows, of {_named(key)}")
            planned.append((by_library.pop(key), row))
            if row.get("logic_file"):
                wrote[group].add(planned[-1][0])
    if by_library:
        raise ValueError(f"{sorted(by_library.values())[0]}: a record of no row of the job")
    # One freeze entry per published row, each with a logic file of its own; and the files
    # the workers reported writing are exactly the sealed ones, with their sealed hashes.
    entries = [*check["published"], *check["mx_published"]]
    published = {item["record"]: item for item in entries}
    if (
        len(published) != len(entries)
        or len({item["file"] for item in entries}) != len(entries)
        or any({i["record"] for i in check[e]} != wrote[g] for e, g in zip(_PUBLISHED, _ROWS))
    ):
        raise ValueError(f"{given}: its published libraries are not its rows with a logic file")
    written = {name: sha for name, sha in hashes.items() if name not in (JOB, FORMS)}
    written.update({item["file"]: item["sha256"] for item in entries})
    if job.get("written") != written:
        raise ValueError(f"{given}: the files its workers wrote are not the files it seals")
    logic = {}
    for name, row in planned:
        record = records[name]
        context.name = name
        audit = context.audited(record)
        kernels = record.get("kernels") or []
        listed = [k.get("solution_uid") if isinstance(k, dict) else None for k in kernels]
        item = published.get(name)
        if item is None and (
            record.get("logic_file") or "sha256" in (record.get("loader_check") or {})
        ):
            raise ValueError(f"{name}: it names a logic file that the job does not publish")
        if item is not None:
            path = f"{context.recorded}/{item['file']}"
            if (
                _library(item, row=True) != _library(record)
                or not record.get("logic_file") == row.get("logic_file") == path
                or (record.get("loader_check") or {}).get("sha256") != item["sha256"]
                or (item.get("record_sha256"), item.get("audit")) != (hashes[name], audit)
                or item.get("audit_sha256") != hashes[audit]
                or not len(listed) == record.get("kernel_count") == row.get("kernels") > 0
            ):
                raise ValueError(f"{name}: the freeze entry, the row and the record disagree")
            data = logic_files[item["file"]]  # the bytes the freeze check hashed
            in_file = _solution_uids(item["file"], data)
            for uid in in_file:
                context.add(uid, item["file"])
            # The freeze's binding, on UIDs as TensileLite reads them. Each kernel of the
            # record is one row of the file, and the freeze entry lists the record's.
            keys = [uid_key(uid) for uid in in_file]
            if len(set(keys)) != len(keys) or sorted(keys, key=repr) != sorted(
                map(uid_key, listed), key=repr
            ):
                raise ValueError(f"{item['file']}: its solutions are not the kernels of {name}")
            if item.get("solution_uids") != listed:
                raise ValueError(f"{name}: the freeze does not list its SolutionUIDs")
            logic[item["file"]] = context.lines(item["file"], data, in_file)
        for uid in listed:
            if uid is not None:
                context.add(uid, name)
    found = {
        JOB: context.normalize(JOB, JOB, job),
        FROZEN: context.normalize(FROZEN, FROZEN, frozen),
        SCOPE: context.normalize(SCOPE, SCOPE, scope),
    }
    if FORMS in documents:
        found[FORMS] = context.normalize(FORMS, FORMS, documents[FORMS])
    for name, record in records.items():
        found[name] = context.normalize(name, LIBRARY, record)
    found.update(logic)
    orphan = sorted(n for n in files if n.startswith("audit/") and n not in context.audits)
    if orphan:
        raise ValueError(f"{orphan[0]}: an audit of no worker or helper the records list")
    # The guard policy, as recorded, which is what the rules leave out of the view.
    policy = {}
    for rule in RUN_DEPENDENT:
        for where in rule.where if rule.how == APART else ():
            value = {JOB: job, FROZEN: frozen}[where]
            for key in rule.path:
                value = value.get(key, _GONE) if isinstance(value, dict) else _GONE
            if value is not _GONE:
                policy.setdefault(where, {})[".".join(rule.path)] = value
    return found, policy, check["digest"]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(view):
    """The sha256 of the canonical JSON of a view."""
    return hashlib.sha256(_canonical(view).encode()).hexdigest()


def time_limited(view):
    """``[{"library", "file", "integer_status"}]`` of the libraries of a view whose minimum-cover
    solve stopped on its time limit, with or without a solution. What such a solve reports
    depends on the load of the machine in any build."""
    found = []
    for name, record in sorted(view.items()):
        cover = record.get("minimum_cover") if _is_record(name) else None
        status = cover.get("integer_status") if isinstance(cover, dict) else None
        if isinstance(status, str) and "time limit" in status.lower():
            library = _named(_library(record))
            found.append({"library": library, "file": name, "integer_status": status})
    return found


def _owners(view):
    """``{place: library}`` of a view, where a place is the file of each record and logic file,
    each row of the job record and each entry of the freeze record."""
    found = {(name,): _named(_library(doc)) for name, doc in view.items() if _is_record(name)}
    for group in _PUBLISHED:
        for index, item in enumerate(view[FROZEN].get(group) or []):
            library = _named(_library(item, row=True))
            found[(item["file"],)] = found[FROZEN, group, index] = library
    for group in _ROWS:
        for index, row in enumerate(view[JOB].get(group) or []):
            found[JOB, group, index] = _named(_library(row, row=True))
    return found


def _text(path):
    """A key path as text (``kernels[2].searched_parameters.a``), or ``line 12`` in a logic file."""
    if _is_logic(path[0]):
        return " ".join(f"line {part + 1}" for part in path[1:])
    text = ""
    for part in path[1:]:
        if isinstance(part, int):
            text += f"[{part}]"
        elif _PLAIN.match(part):
            text += f".{part}" if text else part
        else:
            text += f"[{json.dumps(part)}]"
    return text


def _brief(value, length=160):
    """A value as a difference shows it. That is itself if short, else the start of its JSON
    with its length and sha256, so that two long values never read the same."""
    text = _canonical(value)
    if len(text) <= length:
        return value
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    return f"{text[:length]}... ({len(text)} characters of JSON, sha256 {sha})"


def _same(a, b):
    """Whether two values that are not both mappings or both lists print the same JSON."""
    if type(a) is not type(b) or isinstance(a, (dict, list)):
        return False
    return repr(a) == repr(b) if isinstance(a, float) else a == b  # -0.0 is not 0.0


def _equal(a, b):
    return next(_differences(a, b), None) is None


def _differences(a, b, path=()):
    """``(path, a's value, b's value)`` wherever two documents differ, depth first."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            if key in a and key in b:
                yield from _differences(a[key], b[key], (*path, key))
            else:
                yield (*path, key), a.get(key, _GONE), b.get(key, _GONE)
    elif isinstance(a, list) and isinstance(b, list):
        for index in range(max(len(a), len(b))):
            if index < len(a) and index < len(b):
                yield from _differences(a[index], b[index], (*path, index))
            else:
                yield (
                    (*path, index),
                    a[index] if index < len(a) else _GONE,
                    b[index] if index < len(b) else _GONE,
                )
    elif not _same(a, b):
        yield path, a, b


def _apart(a, b):
    """``{"equal", "differences"}`` of two guard policies (``guard_policy``), compared as
    recorded. A difference names its record and key path and holds both values as they are
    recorded, a list of roots whole, in its order and with its repeats; a job that does not
    record the place has no value."""
    found = []
    for name in sorted(a.keys() | b.keys()):
        one, other = a.get(name, {}), b.get(name, {})
        for path in sorted(one.keys() | other.keys()):
            mine, theirs = one.get(path, _GONE), other.get(path, _GONE)
            if _GONE not in (mine, theirs) and json.dumps(mine) == json.dumps(theirs):
                continue
            item = {"file": name, "path": path}
            item.update({} if mine is _GONE else {"a": mine})
            item.update({} if theirs is _GONE else {"b": theirs})
            found.append(item)
    return {"equal": not found, "differences": found}


def compare(job_a, job_b, limit=LIMIT):
    """Whether two finished jobs are the same build, as ``{"identical", "digests", "verdicts",
    "differences", "difference_count", "guard_policy", "time_limited", "normalized"}``.

    ``differences`` holds the first ``limit`` places the two views differ in, each with ``file``,
    ``path`` (a key path; the line, in a logic file), ``library`` if the place is one's
    (``library_b`` too, if it is another's in job B) and the values ``a`` and ``b``, of which the
    job that does not have the place has none. ``guard_policy`` compares what the two sessions
    recorded of their guards (``guard_policy``), as recorded. It is information about where and how
    the jobs were built, and no part of ``identical`` or of a digest. ``time_limited`` lists the
    libraries of either job whose minimum-cover solve stopped on its time limit (``time_limited``).
    They are compared like everything else, and such a solve is a likely cause of a difference
    there. ``normalized`` is ``RUN_DEPENDENT``. Raises ValueError if either job cannot be viewed
    (``view``).
    """
    viewed = [_viewed(job_a), _viewed(job_b)]
    views = [found for found, _ in viewed]
    digests = [digest(found) for found in views]
    owners = [_owners(found) for found in views]
    found, count = [], 0
    for path, a, b in _differences(*views):
        count += 1
        if len(found) < limit:
            mine, other = (each.get(path[:1]) or each.get(path[:3]) for each in owners)
            found.append(
                {
                    "file": path[0],
                    **({"library": mine or other} if mine or other else {}),
                    **({"library_b": other} if mine and other and mine != other else {}),
                    "path": _text(path),
                    **({} if a is _GONE else {"a": _brief(a)}),
                    **({} if b is _GONE else {"b": _brief(b)}),
                }
            )
    if (count == 0) != (digests[0] == digests[1]):  # the walk and the digest always agree
        raise ValueError(f"{job_a}, {job_b}: {count} differences, digests {digests}")
    return {
        "identical": count == 0,
        "digests": digests,
        "verdicts": [each[JOB]["verdict"]["status"] for each in views],
        "differences": found,
        "difference_count": count,
        "guard_policy": _apart(viewed[0][1], viewed[1][1]),
        "time_limited": [
            {"job": side, **item} for side, each in zip("ab", views) for item in time_limited(each)
        ],
        "normalized": normalized(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.identity",
        description="Compare two frozen zero-shot jobs (exit 0 and 'identical: DIGEST': the "
        "same build; exit 1 and 'different: ...': they differ), or print the digest of one. "
        "Exit 2: a job cannot be viewed, or another error of this command. After the result "
        "a line 'guard policy: equal' or 'guard policy: differs' compares what the two "
        "sessions recorded of their guards: information, no part of the result or the status "
        "(two jobs with different guard policies can be identical, with exit 0). Of the "
        "output a build check kept only its counts are compared: a warning or a diagnostic "
        "line in it cannot change the result.",
        epilog="Python itself exits 1 if it cannot import the package: read the first word of "
        "the output, not the status alone. The output is valid JSON with --json and --view.",
    )
    parser.add_argument("job_a", metavar="JOB_A", help="a frozen job directory")
    parser.add_argument("job_b", metavar="JOB_B", nargs="?", help="the job to compare it with")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument(
        "--limit", type=int, default=LIMIT, metavar="N", help=f"differences listed ({LIMIT})"
    )
    parser.add_argument(
        "--view", action="store_true", help="with one job: print its canonical view as JSON"
    )
    args = parser.parse_args(argv)
    if args.view and args.job_b is not None:
        parser.error("--view takes one job")
    try:
        if args.job_b is None:
            found = view(args.job_a)
            result = {"digest": digest(found), "time_limited": time_limited(found)}
            text = result["digest"]
            if args.view:
                text = json.dumps(found, indent=1, sort_keys=True, allow_nan=False)
        else:
            result = compare(args.job_a, args.job_b, max(0, args.limit))
            text = _report(result)
        if args.json and not args.view:
            text = json.dumps(result, indent=1, allow_nan=False)
        print(text)
        for item in result["time_limited"] if not args.json else ():
            where = f"job {item['job']}, " if "job" in item else ""
            status = item["integer_status"]
            print(
                f"time-limited minimum cover ({where}{item['library']}): {status}", file=sys.stderr
            )
        sys.stdout.flush()
    except Exception as error:  # noqa: BLE001 - exit 1 must only ever mean that two jobs differ
        why = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        print(f"identity: {why}", file=sys.stderr)
        return 2
    return 0 if args.job_b is None or result["identical"] else 1


def _report(result):
    """The lines a comparison prints, "identical" or "different" with the digests, each
    difference, then the guard policy."""
    if result["identical"]:
        lines = [f"identical: {result['digests'][0]}"]
    else:
        lines = [f"different: {result['digests'][0]} {result['digests'][1]}"]
    for item in result["differences"]:
        library = " and ".join(item[name] for name in ("library", "library_b") if name in item)
        sides = " | ".join(repr(item[side]) if side in item else ABSENT for side in "ab")
        lines.append(f"  {item['file']}{library and f' ({library})'}: {item['path']}: {sides}")
    more = result["difference_count"] - len(result["differences"])
    if more > 0:
        lines.append(f"  and {more} more")
    policy = result["guard_policy"]
    lines.append(f"guard policy: {'equal' if policy['equal'] else 'differs'}")
    for item in policy["differences"]:
        sides = " | ".join(repr(item[side]) if side in item else ABSENT for side in "ab")
        lines.append(f"  {item['file']}: {item['path']}: {sides}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
