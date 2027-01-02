# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Freeze a zero-shot job as its last step, and verify a freeze later.

``freeze`` first reconciles every published library with what its worker validated. The bytes
on disk have the sha256 the loader accepted, the worker record and its audit exist, and the
record's kernel list is the file's. Every logic file, worker record and audit must also have
the sha256 its worker returned to the build (the job's ``written``), and the job record the
sha256 of the bytes the build wrote, so a file edited after it was written is not sealed. Each
file is read once, so what is parsed is what is hashed. It then writes ``libraries.sha256`` (each
published logic file), ``freeze.json`` (the list digest, the sha256 of the job record, the
per-library records and audits, the gate's form rows, the published libraries with their
solution UIDs, provenance, verdict, gate, time) and ``FROZEN`` (the sha256 of ``freeze.json``),
and makes the frozen files and the library directories read-only in place. Read-only modes are
a convenience. The owner can undo them, so ``verify`` recomputes every hash and reports the
first mismatch. The job root stays writable for ``evaluation/``, which is outside the frozen
set.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import functools
import hashlib
import io
import json
import os
import stat
import sys
from pathlib import Path

from . import helpers
from . import names as names_module
from .provenance import sha256_file as _sha

SCHEMA = "kintsugi.zero-shot-freeze/1"
LIST, RECORD, MARK = "libraries.sha256", "freeze.json", "FROZEN"
JOB = "zero-shot-job.json"
UNFROZEN = ("evaluation", "withdrawn-audit")  # evaluation outputs; quarantined, unpublished files
FORMS = "coverage-forms.json"  # the probed form rows the job's gate was computed from
LOGIC = (".yaml", ".yml")


class FreezeError(RuntimeError):
    """A job that cannot be frozen, or a freeze that does not verify."""


def _relative(path, root):
    return Path(path).resolve().relative_to(root).as_posix()


def _logic_files(root):
    """Every logic YAML under ``root`` outside the unfrozen directories, relative and sorted."""
    found = []
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if parts[0] in UNFROZEN or parts[0].startswith(".staging-"):
            continue
        if path.suffix in LOGIC and path.is_file():
            found.append(path.relative_to(root).as_posix())
    return sorted(found)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _record_names(root):
    """The per-library records, the worker audits and the gate's form rows under ``root``, by
    the name each has there. ValueError for one reached through a symbolic link, which would
    stand for another file."""
    names = []
    paths = [*root.glob("*/record_*.json"), *root.glob("audit/*.json"), *root.glob(FORMS)]
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        if path.resolve() != path:
            raise ValueError(f"{name}: a symbolic link, not a file a worker wrote")
        names.append(name)
    return names


def is_uid(value):
    """Whether ``value`` can be a SolutionUID. TensileLite writes text, older files integers."""
    return (isinstance(value, str) and bool(value)) or type(value) is int


def _solution_uids(path):
    """The SolutionUID of every solution a logic file holds, in file order."""
    return _solutions_in(Path(path).read_bytes())


def _solutions_in(data):
    """The SolutionUID of every solution the bytes of a logic file hold, in file order."""
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    library = yaml.load(data, Loader=loader)  # nosec B506 - a safe loader either way
    solutions = library.get("Solutions") if isinstance(library, dict) else None
    if not isinstance(solutions, list):
        raise ValueError("no Solutions list")
    return [item.get("SolutionUID") if isinstance(item, dict) else None for item in solutions]


def _reconcile(root, row, read=None, made=()):
    """The published library of a job row, checked against the worker's record, its audit and
    the bytes on disk, with the sha256 of each. Every file is read once, so the entry describes
    the bytes those hashes are of. FreezeError names the first thing that does not agree.

    ``read`` is what ``_read_ahead`` read of the row ahead of its turn, with the worker's
    record as parsed there and what was asked of its helpers there (``_unaccounted``). It
    replaces the reads made here. ``made`` is ``(_solutions_in(logic bytes),)`` where a check
    process parsed them."""
    if read is None:
        from . import mx

        name = row.get("mx") or f"{row.get('type')} {row.get('layout')}"
        path = Path(row["logic_file"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FreezeError(f"published file {row['logic_file']} is missing or outside {root}")
        tag = mx.tag(row.get("layout"), row.get("mx"))
        record_path = path.parent / f"record_{tag}.json"
        audit_path = root / "audit" / f"{path.parent.name}_{tag}.json"
    else:
        name, path, record_path, audit_path = read[:4]
    try:
        logic_bytes, record_bytes, audit_bytes = (
            read[4:7] if read else (found.read_bytes() for found in (path, record_path, audit_path))
        )
        # Read under today's names; the bytes that are hashed are the ones that were read.
        record = read[7] if read else names_module.current("library", json.loads(record_bytes))
        audit = names_module.current("audit", json.loads(audit_bytes))
        in_file = made[0] if made else _solutions_in(logic_bytes)
    except (OSError, ValueError, TypeError) as error:
        raise FreezeError(f"{name}: unreadable record, audit or logic file: {error}") from None
    sha = _digest(logic_bytes)
    uids = [kernel.get("solution_uid") for kernel in record.get("kernels") or []]
    checks = (
        (
            record.get("type") == row.get("type")
            and record.get("layout") == row.get("layout")
            and (not row.get("mx") or (record.get("mx") or {}).get("case") == row.get("mx"))
        )
        or "the worker record is of another library",
        Path(str(record.get("logic_file"))).resolve() == path
        or "the worker record names another logic file",
        (record.get("loader_check") or {}).get("sha256") == sha
        or "the file's bytes are not the ones the worker validated and published",
        (bool(uids) and all(is_uid(uid) for uid in uids) and len(set(uids)) == len(uids))
        or "the worker record lists no kernels, or kernels without distinct solution UIDs",
        len(uids) == record.get("kernel_count") == row.get("kernels")
        or "the kernel counts of the row, the worker record and its kernel list differ",
        sorted(in_file, key=repr) == sorted(uids, key=repr)
        or "the logic file's solutions are not the worker record's kernels",
        (audit.get("clean") is True and not audit.get("violations"))
        or "the worker's file-read audit is not clean",
        (
            _unaccounted(read[8], record, audit_path)
            if read
            else helpers.unaccounted(record.get("file_read_audit") or {}, audit_path)
        )
        is None
        or "a helper's file-read audit is missing or not clean",
    )
    for problem in checks:
        if problem is not True:
            raise FreezeError(f"{name}: {problem}")
    return {
        "type": row["type"],
        "layout": row["layout"],
        **({"mx": row["mx"]} if row.get("mx") else {}),
        "file": _relative(path, root),
        "sha256": sha,
        "record": _relative(record_path, root),
        "record_sha256": _digest(record_bytes),
        "audit": _relative(audit_path, root),
        "audit_sha256": _digest(audit_bytes),
        "solution_uids": uids,
    }


def _beside(rows):
    """Whether rows are read ahead of the row being reconciled (``_read_ahead``). They are in a
    build of the driver's command line (``coverage.stated``) when the rows are a list."""
    stated = getattr(sys.modules.get(f"{__package__}.coverage"), "stated", None)
    return stated is not None and stated() and isinstance(rows, (list, tuple))


class _Other(Exception):
    """Raised where a loop that reads ahead finds something that is not a regular file."""


def _opened(path):
    """A descriptor of ``path``, opened without waiting for what it names."""
    return os.open(os.fspath(path), os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)


def _bytes_of(path):
    """``path.read_bytes()`` for a loop that reads ahead. It returns the bytes of a regular file
    from one open and raises the errors of that call. Anything else could keep a reader
    waiting, so it raises ``_Other`` after asking the opened descriptor for its kind, without
    reading."""
    descriptor = _opened(path)
    try:
        found = os.fstat(descriptor)
        if not stat.S_ISREG(found.st_mode):
            raise _Other(path)
        pieces, most = [], min(found.st_size + 1, 1 << 30)
        while piece := os.read(descriptor, most):
            pieces.append(piece)
            most = 1 << 16
    finally:
        os.close(descriptor)
    return b"".join(pieces)


def _text_of(read, path):
    """``path.read_text()`` for a loop that reads ahead. It returns the text of a regular file
    from one open, raises the errors of that call, and keeps the text in ``read`` with the
    sha256 of its bytes (``{path: (text, sha256)}``). It raises ``_Other``, reading nothing,
    for what could keep a reader waiting, which is a file whose open would wait or anything
    but a regular file. The kind is asked of the name before the open, so that a writer
    waiting on a FIFO is not answered by the question, and of the descriptor after it. A name
    given to such a FIFO between the two calls is opened, which answers its writer, and not
    read."""
    encoding = io.text_encoding(None)  # before the open, as ``read_text`` asks it
    try:
        regular = stat.S_ISREG(os.stat(path).st_mode)
    except (OSError, ValueError):
        regular = True  # the open says what is wrong with the name
    if not regular:
        raise _Other(path)
    try:
        data = _bytes_of(path)
    except BlockingIOError:
        raise _Other(path) from None
    with io.TextIOWrapper(io.BytesIO(data), encoding=encoding) as held:
        text = held.read()
    read[path] = text, _digest(data)
    return text


def _text_kept(read, path):
    """The text ``_text_of`` kept of ``path`` in ``read``, or ``path.read_text()`` for a file it
    did not read."""
    return read[path][0] if path in read else path.read_text()


def _unaccounted(kept, record, audit_path):
    """``helpers.unaccounted`` of a row that was read ahead, in the row's turn. ``kept`` is
    what the call gave or raised when the row was read, ``(value, error)``. The value is
    returned, or the error raised here. Where a helper's audit could have kept that call
    waiting, ``kept`` is the audits read before it (``_text_of``). The call is then made
    here and reads that audit and those after it from their files."""
    if isinstance(kept, dict):
        reader = functools.partial(_text_kept, kept)
        return helpers.unaccounted(record.get("file_read_audit") or {}, audit_path, reader)
    value, error = kept
    if error is not None:
        raise error
    return value


def _read_ahead(root, rows, sealed):
    """Yield ``((row, read), made)`` for every row of ``rows`` that has a logic file, in the
    rows' order, as the arguments of ``_reconcile(root, row, read, made)``.

    Rows are read by the first statements of ``_reconcile``, repeated here, up to one row per
    check process ahead of the row being reconciled (``coverage.window``). Each file is read
    once, in the order ``_reconcile`` reads it, and a check process parses the logic bytes.
    The audits of the row's helpers are read next, by ``helpers.unaccounted`` as ``_reconcile``
    calls it, and its result or error goes with the row. ``sealed`` gets the sha256 of every
    audit read here (``{name: sha256}``), so the freeze seals a helper's audit as it was judged.
    An error of a row's read is raised in the row's turn, and no row after it is read.

    Reading ahead ends at a row whose helper check finds a problem or raises, and at a file
    that could keep a reader waiting. The rows before it are reconciled and the check processes
    let go first, and the rows after it are read by ``_reconcile`` in their turn (``read`` is
    None). If one of the row's own files is not regular (``_bytes_of``), the row itself is left
    to ``_reconcile`` too, which opens its files once more. If a helper's audit could wait
    (``_text_of``), the row is reconciled with what was read for it, and that audit and those
    after it are read in the row's turn, so none of the row's files is opened twice."""
    coverage = sys.modules[f"{__package__}.coverage"]
    most = sum(1 for row in rows if isinstance(row, dict) and row.get("logic_file"))
    at, last, read = 0, False, None  # rows[at:] are not read ahead; ``last`` says rows[at] was read
    with coverage.window(_solutions_in, most) as ahead:
        while at < len(rows):
            row = rows[at]
            try:
                if not row.get("logic_file"):
                    at += 1
                    continue
                from . import mx

                name = row.get("mx") or f"{row.get('type')} {row.get('layout')}"
                path = Path(row["logic_file"]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise FreezeError(
                        f"published file {row['logic_file']} is missing or outside {root}"
                    )
                tag = mx.tag(row.get("layout"), row.get("mx"))
                record_path = path.parent / f"record_{tag}.json"
                audit_path = root / "audit" / f"{path.parent.name}_{tag}.json"
                try:
                    logic_bytes, record_bytes, audit_bytes = (
                        _bytes_of(found) for found in (path, record_path, audit_path)
                    )
                    record = names_module.current("library", json.loads(record_bytes))
                except (OSError, ValueError, TypeError) as error:
                    raise FreezeError(
                        f"{name}: unreadable record, audit or logic file: {error}"
                    ) from None
            except _Other:  # left, with the rows after it, to ``_reconcile``
                break
            except Exception as error:  # noqa: BLE001 - raised at this row's turn
                ahead.hold(error)
                at = len(rows)
                break
            read = name, path, record_path, audit_path, logic_bytes, record_bytes, audit_bytes
            audits = {}  # of the row's helpers, as read here, {path: (text, sha256)}
            try:  # the audits of the row's helpers, read where ``_reconcile`` reads them
                listed = record.get("file_read_audit") or {}
                reader = functools.partial(_text_of, audits)
                helped = helpers.unaccounted(listed, audit_path, reader), None
            except _Other:  # that audit and those after it are read in the row's turn
                helped = audits
            except Exception as error:  # noqa: BLE001 - raised where ``_reconcile`` asks
                helped = None, error
            for found, (_, sha) in audits.items():  # sealed as they were judged
                sealed[found.relative_to(root).as_posix()] = sha
            read = (*read, record, helped)
            if isinstance(helped, dict) or helped[0] is not None or helped[1] is not None:
                last = True  # reconciled when no check process is left; nothing is read after it
                break
            at += 1
            ahead.reading(len(logic_bytes))
            ahead.add((row, read), logic_bytes)
            while ahead.full():
                yield ahead.next()
        while ahead:
            yield ahead.next()
    # No check process is left, and nothing is read ahead from here on.
    if last:
        yield (rows[at], read), ()
        at += 1
    for row in rows[at:]:
        if row.get("logic_file"):
            yield (row, None), ()


def _as_written(written, sealing, ahead):
    """FreezeError unless ``sealing`` (``{relative path: sha256}`` of the logic files, worker
    records and audits about to be frozen) is exactly what the job's workers reported writing.
    ``ahead`` is ``{relative path: sha256}`` of the helpers' audits as they were judged ahead
    of their library's turn. Such an audit must be what its worker wrote under that hash
    too. Where a record or a worker's audit was judged under its name as well, neither hash
    stands for the other."""
    written = written if isinstance(written, dict) else {}
    for name in sorted(written.keys() | sealing.keys()):
        if name not in written:
            raise FreezeError(f"{name}: no worker of the job reported writing it")
        if name not in sealing:
            raise FreezeError(f"{name}: its worker reported writing it, but it is not in the job")
        if sealing[name] != written[name] or ahead.get(name, written[name]) != written[name]:
            raise FreezeError(f"{name}: not the bytes its worker wrote")


def _writable(path):
    return bool(path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _read_only(path):
    mode = path.stat().st_mode
    path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def freeze(out_dir, result, job_sha256=None):
    """Freeze the job in ``out_dir``; return ``{status, digest, list_digest, ...}``.
    ``job_sha256`` is the sha256 of the job record as the build serialized it. It is what is
    sealed, so ``verify`` fails on a record that is not those bytes.

    Raises FreezeError, freezing nothing, if the job is already frozen, has no job record or
    not the one the build wrote, a published file is outside the job, missing or not what its
    worker validated and recorded (``_reconcile``), two rows publish one file, a logic file is
    not a published library, a logic file, worker record or audit is not what
    ``result["written"]`` holds (``_as_written``), or the gate's form rows are not the file it
    recorded.
    """
    root = Path(out_dir).resolve()
    if (root / MARK).exists() or (root / RECORD).exists():
        raise FreezeError(f"{root} is already frozen")
    if not (root / JOB).is_file():
        raise FreezeError(f"{root} has no {JOB}")
    sealed = {}  # the helpers' audits that were read ahead, {name: sha256}, as they were judged
    with contextlib.ExitStack() as loops:  # ends a loop that reads ahead, whatever happens
        libraries, mx_libraries = (
            (
                [
                    _reconcile(root, row, read, made)
                    for (row, read), made in loops.enter_context(
                        contextlib.closing(_read_ahead(root, rows, sealed))
                    )
                ]
                if _beside(rows := result.get(name) or [])
                else [_reconcile(root, row) for row in rows if row.get("logic_file")]
            )
            for name in ("libraries", "mx_libraries")
        )
    every = libraries + mx_libraries
    published = {item["file"]: root / item["file"] for item in every}
    if len(published) != len(every):
        raise FreezeError("two libraries of the job publish the same logic file")
    unlisted = sorted(set(_logic_files(root)) - set(published))
    if unlisted:
        raise FreezeError(f"logic files that are not published libraries: {', '.join(unlisted)}")
    try:
        records = {name: _sha(root / name) for name in _record_names(root)}
    except ValueError as error:
        raise FreezeError(str(error)) from None
    # A helper's audit is sealed under the hash it was judged with. This runs before the loop
    # below so that, for a name that is also a record or a worker's audit, the hash of the
    # parsed bytes stays in the map. ``_as_written`` is given both.
    for name in sealed.keys() & records.keys():
        records[name] = sealed[name]
    for item in every:  # as hashed from the bytes that were parsed
        records[item["record"]] = item["record_sha256"]
        records[item["audit"]] = item["audit_sha256"]
    gate = result.get("coverage") or {}
    forms = gate.get("variants") or {}
    # The build's own file. The hash about to be sealed must be the one the gate recorded.
    if (FORMS in records or forms.get("rows_file")) and (
        forms.get("rows_file") != FORMS or records.get(FORMS) != forms.get("rows_sha256")
    ):
        raise FreezeError(
            f"{forms.get('rows_file') or FORMS} is not the form rows the gate recorded"
        )
    sealing = {name: sha for name, sha in records.items() if name != FORMS}
    sealing.update({item["file"]: item["sha256"] for item in every})
    _as_written(result.get("written"), sealing, sealed)
    if job_sha256 is None or _sha(root / JOB) != job_sha256:
        raise FreezeError(f"{JOB} is not the record the build wrote")
    lines = "".join(
        f"{item['sha256']}  {item['file']}\n"
        for item in sorted(every, key=lambda item: item["file"])
    )
    (root / LIST).write_text(lines)
    list_digest = _sha(root / LIST)
    document = {
        "schema": SCHEMA,
        "list_digest": list_digest,
        "libraries": len(published),
        "job_record": {"file": JOB, "sha256": job_sha256},
        "records": records,
        "published": libraries,
        # MX libraries are listed apart, because the evaluation tools read ``published`` by
        # (type, layout).
        "mx_published": mx_libraries,
        "arch": result.get("arch"),
        "scope": result.get("scope"),
        "provenance": result.get("provenance"),
        "verdict": result.get("verdict"),
        "gate": {"passes": gate.get("passes"), "reasons": gate.get("reasons")},
        "frozen_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    (root / RECORD).write_text(json.dumps(document, indent=1, sort_keys=True, default=str) + "\n")
    digest = _sha(root / RECORD)
    (root / MARK).write_text(digest + "\n")
    frozen = [root / name for name in (LIST, RECORD, MARK, JOB)]
    frozen += [published[name] for name in published]
    frozen += [root / name for name in document["records"]]
    for path in frozen:
        _read_only(path)
    for directory in sorted({path.parent for path in frozen} - {root}):
        _read_only(directory)
    return {
        "status": "frozen",
        "digest": digest,
        "list_digest": list_digest,
        "libraries": len(published),
        "dir": str(root),
    }


def verified(out_dir):
    """The result of ``verify`` and, for a verified freeze, the bytes of the job record and of
    every worker record and audit as they were hashed (``{relative name: bytes}``), as
    ``(check, files)``. A reader that parses these reads what the freeze sealed, not a later
    file."""
    root = Path(out_dir).resolve()
    if not (root / MARK).is_file():
        return {"status": "not frozen", "dir": str(root), "detail": f"no {MARK} in {root}"}, {}

    def mismatch(detail):
        return {"status": "mismatch", "dir": str(root), "detail": detail}, {}

    files = {}
    try:
        digest = (root / MARK).read_text().strip()
        record_bytes = (root / RECORD).read_bytes() if (root / RECORD).is_file() else None
        if record_bytes is None or _digest(record_bytes) != digest:
            return mismatch(f"{RECORD} does not match {MARK}")
        document = names_module.current("freeze", json.loads(record_bytes))
        if document.get("schema") != SCHEMA:
            return mismatch(f"unknown freeze schema {document.get('schema')!r}")
        list_bytes = (root / LIST).read_bytes()
        if _digest(list_bytes) != document["list_digest"]:
            return mismatch(f"{LIST} does not match its recorded digest")
        listed = {}
        for line in list_bytes.decode().splitlines():
            sha, name = line.split("  ", 1)
            listed[name] = sha
        for name, sha in sorted(listed.items()):
            path = root / name
            if not path.is_file():
                return mismatch(f"{name}: missing")
            if _sha(path) != sha:
                return mismatch(f"{name}: content changed")
        added = sorted(set(_logic_files(root)) - set(listed))
        if added:
            return mismatch(f"{added[0]}: not in the frozen list")
        job = document["job_record"]
        files[job["file"]] = (root / job["file"]).read_bytes()
        if _digest(files[job["file"]]) != job["sha256"]:
            return mismatch(f"{job['file']}: content changed")
        names = _record_names(root)
        for name, sha in sorted(document["records"].items()):
            if name not in names:
                return mismatch(f"{name}: missing")
            files[name] = (root / name).read_bytes()
            if _digest(files[name]) != sha:
                return mismatch(f"{name}: content changed")
        extra = sorted(set(names) - set(document["records"]))
        if extra:
            return mismatch(f"{extra[0]}: not in the frozen records")
        published, mx_published = document["published"], document.get("mx_published") or []
        if {item["file"]: item["sha256"] for item in published + mx_published} != listed:
            return mismatch("the published libraries are not the frozen list")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return mismatch(f"{type(error).__name__}: {error}")
    writable = [name for name in [*listed, LIST, RECORD, MARK] if _writable(root / name)]
    check = {
        "status": "verified",
        "dir": str(root),
        "digest": digest,
        "list_digest": document["list_digest"],
        "libraries": len(listed),
        "arch": document.get("arch"),
        "verdict": document.get("verdict"),
        "published": published,
        "mx_published": mx_published,
        "read_only": {"checked": "reported only; hashes are what verify", "writable": writable},
    }
    return check, files


def verify(out_dir):
    """``{status: verified | not frozen | mismatch, ...}``, with every hash recomputed."""
    return verified(out_dir)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.freeze",
        description="Verify a frozen zero-shot job: exit 0 if every hash matches, else 1.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="recompute every hash of a frozen job")
    check.add_argument("dir")
    args = parser.parse_args(argv)
    result = verify(args.dir)
    print(json.dumps(result, indent=1))
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(main())
