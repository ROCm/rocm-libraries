# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the evaluation of a frozen zero-shot job keeps under ``evaluation/``, and the lock its
calls take turns with.

``locked`` is one lock per job directory, honoured by every process and thread. A plan is
published, and a result set stored and summarized, under it, and a reader holds it while it
compares the summary with the result sets, so no call reports or reads another call's
unfinished state. ``publish`` retains the receipt of a plan (``kintsugi.eval-receipt/1``, the
freeze digest and the sha256 of ``plan.json``) before the plan itself, once. A plan that is
missing or is not the one its receipt names is never replaced. ``append`` stores a result set
(``kintsugi.eval-result-set/1``, the rows of one ``record`` call) under the next number with
the sha256 of the result set before it, so the sha256 of the latest one stands for the whole
history. ``result_sets`` reads the history back and refuses a file that repeats a JSON field,
is out of sequence or does not follow the one before it. A job that stored result sets under
their earlier name keeps its directory, and its files read through ``names``.

The owner of the directory can rewrite any of these files. The receipt and the result-set
digests show a change only to a caller that kept them, as the freeze digest does for the
freeze.
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path

from ...schema import atomic_write, decode, encode, sha256
from . import names

DIRECTORY = Path("evaluation")
RESULT_SETS = DIRECTORY / "result-sets"
PLAN = "plan.json"
RECEIPT = "receipt.json"
LOCK = ".lock"
RECEIPT_SCHEMA = "kintsugi.eval-receipt/1"
RESULT_SET_SCHEMA = "kintsugi.eval-result-set/1"
MALFORMED = {"file": str, "row": int, "id": (str, type(None)), "problem": str}

_held = threading.local()


@contextlib.contextmanager
def locked(root, *, shared=False):
    """Hold the evaluation lock of the job in ``root``, alone or ``shared`` with other readers.

    A thread that holds the lock may ask for it again, as a call that reads back what it wrote
    does. RuntimeError if a reader asks to write. A reader of a job that never had a plan takes
    no lock and creates nothing, since there is no call for it to wait for.
    """
    import fcntl

    root = Path(root).resolve()
    held = _held.__dict__.setdefault("roots", {})
    if root in held:
        if held[root] and not shared:
            raise RuntimeError(f"this thread already holds the evaluation lock of {root} to read")
        yield
        return
    path = root / DIRECTORY / LOCK
    with contextlib.ExitStack() as stack:
        if not shared:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(open(path, "ab"))
            fcntl.flock(handle, fcntl.LOCK_EX)
        elif path.is_file():
            handle = stack.enter_context(open(path, "rb"))
            fcntl.flock(handle, fcntl.LOCK_SH)
        held[root] = shared
        try:
            yield
        finally:
            del held[root]


def receipt(root):
    """The retained receipt of the job's plan, ``{schema, freeze_digest, plan_sha256}``, or
    None if no plan was issued. ValueError if the file is not a receipt."""
    path = Path(root) / DIRECTORY / RECEIPT
    if not path.exists():
        return None
    document = decode(path.read_bytes())
    fields = ("freeze_digest", "plan_sha256")
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", *fields}
        or document["schema"] != RECEIPT_SCHEMA
        or not all(isinstance(document[name], str) for name in fields)
    ):
        raise ValueError(f"{RECEIPT} is not a {RECEIPT_SCHEMA} record")
    return document


def publish(root, freeze_digest, data):
    """Publish ``data`` as the job's plan, its receipt first, and return the plan's sha256.

    FileExistsError, publishing nothing, if the job has a receipt or a plan. The caller holds
    the lock.
    """
    out = Path(root) / DIRECTORY
    digest = sha256(data)
    issued = {"schema": RECEIPT_SCHEMA, "freeze_digest": freeze_digest, "plan_sha256": digest}
    atomic_write(out / RECEIPT, encode(issued), overwrite=False)
    try:
        atomic_write(out / PLAN, data, overwrite=False)
    except BaseException:
        (out / RECEIPT).unlink()  # no plan was issued under it
        raise
    for name in (RECEIPT, PLAN):
        (out / name).chmod(0o444)
    return digest


def result_set_directory(root):
    """Where the job in ``root`` keeps its result sets. That is ``RESULT_SETS``, or the directory
    of their earlier name in a job that already holds one (``names.stored``)."""
    return names.stored(root, RESULT_SETS)


def append(root, document, earlier):
    """Store ``document`` as the result set after ``earlier`` (what ``result_sets`` returned)
    and return ``(number, sha256)`` of the stored file. FileExistsError if that number is
    taken."""
    number = len(earlier) + 1
    previous = earlier[-1]["sha256"] if earlier else None
    data = encode(dict(document, schema=RESULT_SET_SCHEMA, result_set=number, previous=previous))
    directory = result_set_directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{number:04d}.json"
    atomic_write(target, data, overwrite=False)
    target.chmod(0o444)
    return number, sha256(data)


def _well_formed(document, number):
    """Whether ``document`` has the shape ``append`` gives result set ``number``."""
    if not isinstance(document, dict) or document.get("schema") != RESULT_SET_SCHEMA:
        return False
    listed, count = document.get("malformed_rows"), document.get("malformed")
    return (
        type(document.get("result_set")) is int
        and document["result_set"] == number
        and all(isinstance(document.get(name), list) for name in ("rows", "files"))
        and isinstance(listed, list)
        and type(count) is int
        and count >= len(listed)
        and all(
            isinstance(item, dict)
            and set(item) == set(MALFORMED)
            and all(isinstance(item[name], kind) for name, kind in MALFORMED.items())
            for item in listed
        )
    )


def ordered(names):
    """Result-set file names by number, so that 10000 follows 9999; a name that is not a number
    comes first, where the sequence check refuses it."""

    def number(name):
        stem = Path(name).stem
        return int(stem) if stem.isascii() and stem.isdigit() else -1

    return sorted(names, key=lambda name: (number(name), name))


def result_sets(root):
    """Every stored result set in order, each with its file ``name``, its ``sha256`` (of the
    stored bytes) and ``earlier``, which says whether it states the schema id of an earlier name
    and was read under today's names (``names``). One of today's schema is read as it stands.

    ValueError, whose text starts with the file name, for a result set that cannot be read,
    repeats a JSON field, is out of sequence or does not name the sha256 of the one before it.
    """
    found, previous = [], None
    paths = {path.name: path for path in result_set_directory(root).glob("*.json")}
    for number, path in enumerate((paths[name] for name in ordered(paths)), 1):
        try:
            data = path.read_bytes()
            document = decode(data)
        except (OSError, ValueError, RecursionError) as error:
            detail = f"{type(error).__name__}: {error}"[:200]
            raise ValueError(f"{path.name} is unreadable: {detail}") from None
        earlier = names.written_earlier("result_set", document)
        if earlier:
            document = names.current("result_set", document)
        if path.name != f"{number:04d}.json" or not _well_formed(document, number):
            raise ValueError(f"{path.name} is unreadable or out of sequence")
        if document.get("previous") != previous:
            before = found[-1]["name"] if found else "the start of the history"
            raise ValueError(
                f"{path.name} does not follow {before}: a result set was changed or removed after "
                "it was recorded"
            )
        previous = sha256(data)
        found.append(dict(document, name=path.name, sha256=previous, earlier=earlier))
    return found
