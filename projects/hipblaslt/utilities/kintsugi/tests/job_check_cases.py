# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the job-check tests have parsed in check processes, a parse with a known value, and
the freeze's own parse and reconciliation behind switches.

A spawned process imports this module by name. ``parse`` is told how to behave by the first
word of the bytes it is given. The words are ``raise`` (it fails), ``die`` (its check process
ends; this process parses the bytes like any other), ``wait <marker>`` (in a check process it
goes on only once the marker file is noted; a marker that is never noted leaves
``<marker>.missed`` behind, which fails the test), ``deep <n>`` (it needs ``n`` frames of
recursion and gives ``n``), and ``lambda``, ``set``, ``nan`` and ``thing`` for a value that
is not plain.

The freeze's functions take theirs from ``STEER`` (JSON). ``notes`` is a directory in which
every process that parses is noted, ``die`` the sha256 of bytes whose parse ends its check
process, and ``judged`` is ``{name: [[from, to], ...]}``, files this process copies over
others before it reconciles the library ``name``.
"""

import hashlib
import json
import multiprocessing
import os
import shutil
import time

from kintsugi.advisor.zeroshot import freeze

STEER = "JOB_CHECKS_STEER"
PATIENCE = 300.0  # seconds a parse waits for its marker before it fails
MISSED = ".missed"  # a note beside a marker that a parse gave up waiting for it
REAL_SOLUTIONS = freeze._solutions_in
REAL_RECONCILE = freeze._reconcile


class Thing:
    """A value of a type no logic file parses to."""

    def __init__(self, made):
        self.made = made

    def __eq__(self, other):
        return isinstance(other, Thing) and other.made == self.made

    def __hash__(self):
        return hash(self.made)


def steer(monkeypatch, named):
    """Set ``STEER`` for what runs after this, here and in processes started later."""
    monkeypatch.setenv(STEER, json.dumps(named))


def _steered():
    return json.loads(os.environ.get(STEER) or "{}")


def _in_worker():
    return multiprocessing.parent_process() is not None


def note(directory, name):
    """One more mark in the note ``name``. A note holds as many marks as the times it was noted."""
    with open(os.path.join(directory, str(name)), "a") as marks:
        marks.write(".")


def _wait(marker):
    """In a check process, go on once ``marker`` is noted. If it never is, that is noted
    beside it for the test to find, and the parse fails."""
    if not _in_worker():
        return
    deadline = time.monotonic() + PATIENCE
    while not os.path.exists(marker):
        if time.monotonic() > deadline:
            note(os.path.dirname(marker), os.path.basename(marker) + MISSED)
            raise RuntimeError(f"stub: nothing noted {marker}")
        time.sleep(0.01)


def _deep(frames):
    return 0 if frames < 1 else 1 + _deep(frames - 1)


def parse(data):
    """A parse of bytes that gives ``{"sha256", "bytes", "pid"}``; see the module for the bytes
    that make it behave otherwise."""
    word, _, rest = bytes(data).partition(b" ")
    if word == b"raise":
        raise ValueError(f"no parse of these bytes in process {os.getpid()}")
    if word == b"die" and _in_worker():
        os._exit(70)
    if word == b"wait":
        marker = rest.split(b"\n")[0].decode()
        if _in_worker():
            note(os.path.dirname(marker), f"started-{os.getpid()}")
        _wait(marker)
        if _in_worker():
            note(os.path.dirname(marker), f"ended-{os.getpid()}")
    if word == b"deep":
        return _deep(int(rest))
    if word == b"lambda":
        return lambda: os.getpid()
    if word == b"set":
        return [{os.getpid(), -1}]
    if word == b"nan":
        return {"pid": os.getpid(), "value": float("nan")}
    if word == b"thing":
        return Thing(os.getpid())
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "pid": os.getpid()}


def solutions(data):
    """``freeze._solutions_in`` in the process that runs it, noted as ``STEER`` says."""
    found = _steered()
    if found.get("notes"):
        note(found["notes"], os.getpid())
    if _in_worker() and hashlib.sha256(data).hexdigest() in (found.get("die") or ()):
        os._exit(70)
    return REAL_SOLUTIONS(data)


def _edit(when, row):
    """Make the edits ``STEER`` names for the library of ``row`` at ``when``, each once."""
    name = row.get("mx") or f"{row.get('type')} {row.get('layout')}"
    for source, target in (_steered().get(when) or {}).get(name) or ():
        shutil.copyfile(source, target)


def reconcile(root, row, read=None, made=()):
    """``freeze._reconcile``, before which this process makes the ``judged`` edits."""
    _edit("judged", row)
    return REAL_RECONCILE(root, row, read, made)
