# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A prepared coverage cache is filled by the driver's prepare step and read by processes that
plan from it or stop. One that only reads it takes an entry as the prepare step published it,
probes nothing and writes nothing; a build that reads it gives the job a build without a
cache gives, on one host or as shares.

The probes are stand-ins that count their calls. They cover one problem type served in every
layout, its form rows and, where a test names them, the MX cases of a type. The jobs are those
of the CPU fakes; the last two tests build with the stub processes of ``parallel_harness``.
CPU only.
"""

import copy
import functools
import json
import os
import re
import tempfile
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi import schema
from kintsugi.advisor.zeroshot import (
    axes,
    coverage,
    driver,
    freeze,
    guard,
    identity,
    mx,
    oracle,
    provenance,
    shapes,
    shares,
)
from kintsugi.advisor.zeroshot import stages as stages_module

from . import parallel_harness as harness
from . import test_shares_merge as merging
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_mx_command import PRE, verdict

ARCH = harness.ARCH
LABEL = "b"
TABLE = {LABEL: {"key": ["S"] * 4}}
PROBES = {"types": len(fakes.LAYOUTS), "forms": 1}  # of one enumeration of the target
SCALED = mx.Case(LABEL, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)  # an MX case with a library
KERNEL = {
    "instruction": [16, 16, 128, 1],
    "pins": {"UseSubtileImpl": True},
    "probe": {"wt0": 4},
    "lattice": {"m": 1, "n": 1, "k": 32},
}
FAILED = {"status": "error", "served": False, "reason": "toolchain: the assembler did not start"}
# What a process keeps of an architecture's probes.
MEMOS = (
    (coverage, "_MATRIX"),
    (coverage, "_VARIANTS"),
    (coverage, "_VARIANT_OWNERS"),
    (coverage, "_MX"),
    (coverage, "_SCORER"),
    (mx, "_MATRIX"),
    (mx, "_SCALED"),
    (mx, "_LIVE"),
    (mx, "_LIBRARY"),
    (mx, "_NATIVE"),
)
STAGE = (ARCH, LABEL, "NN", "{}", "plain")  # what a stage of an MX case keeps for the process


def fresh(monkeypatch):
    """Forget what this process probed, read or prepared, as a new process has."""
    for module, name in MEMOS:
        monkeypatch.setattr(module, name, {})
    monkeypatch.setattr(coverage, "_SPENT", set())


def probes_said(said):
    """The progress lines of a command's output that say a probe ran."""
    return [line for line in said.splitlines() if line.startswith(("checking ", "checked "))]


def mx_cases(status="excluded", **evidence):
    """One case that needs no library, as ``mx._label_rows`` gives it for ``LABEL``."""
    stage = None if status == "served" else "generation"
    row = verdict(mx.plain_case(LABEL, "NN"), status, stage, "no kernel", **evidence)
    return [row], {"refused by the API": 3}


def mx_library():
    """The same with a served scaled case beside it. The job builds its library from the
    kernel the probe found."""
    served = verdict(SCALED)
    passed = {"status": "pass", "reason": "", "kernel": KERNEL}
    served["stages"] = dict(served["stages"], generation=passed)
    rows, refused = mx_cases()
    return [*rows, served], refused


def snapshot(directory):
    """Every file and directory below ``directory``, with its bytes, inode and modification time."""
    found = {}
    for path in sorted(Path(directory).rglob("*")):
        facts = path.stat()
        content = path.read_bytes() if path.is_file() else None
        found[path.relative_to(directory).as_posix()] = (content, facts.st_ino, facts.st_mtime_ns)
    return found


def kinds(directory):
    """The kinds of the cache entries in ``directory``, sorted."""
    return sorted(path.name.partition("-")[0] for path in Path(directory).glob("*.json"))


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A made-up target with counted probes, no cache, and the job fakes for ``LABEL``.

    ``calls`` counts the probes, ``keys`` replaces a part of the cache key, ``verdicts``
    changes the type probe's answer for a layout and ``reasons`` the form probe's (the form
    is then unresolved there, for that reason), ``mx`` names the MX labels with what their
    probe gives, and ``cache`` is a directory apart from any job.
    """
    found = SimpleNamespace(
        calls=dict.fromkeys((*PROBES, "mx"), 0),
        keys={},
        verdicts={},
        reasons={},
        mx={},
        cache=tmp_path / "plan" / "cache",
    )

    def probe(arch, label, layout="NN"):
        found.calls["types"] += 1
        answer = {
            "type": label,
            "layout": layout,
            "key": TABLE[label]["key"],
            "status": "served",
            "served": True,
            "reason": "r",
            "ranked_by_origami": True,
        }
        return dict(answer, **found.verdicts.get(layout, {}))

    def variants(arch, rows, workers=1, progress=None):
        found.calls["forms"] += 1
        forms = []
        for row in rows:  # a form is probed in the layouts the matrix serves
            served = [
                name for name, verdict in row["layouts"].items() if verdict["status"] == "served"
            ]
            layouts = {
                name: "unresolved" if name in found.reasons else "refused" for name in served
            }
            forms.append(
                {
                    "type": row["type"],
                    "variant": "v",
                    "class": "c",
                    "layouts": layouts,
                    "reasons": {name: found.reasons.get(name, "r") for name in served},
                    "status": next(s for s in coverage.VARIANT_STATUSES if s in layouts.values()),
                }
            )
        return forms

    def label_rows(arch, label):
        found.calls["mx"] += 1
        return copy.deepcopy(found.mx[label])  # the process's own rows, as a probe gives them

    fakes.install(monkeypatch, labels=(LABEL,), arch=ARCH)  # the pool, the worker and the gate
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "candidates", lambda: TABLE)
    monkeypatch.setattr(coverage, "layouts", lambda label: fakes.LAYOUTS)
    monkeypatch.setattr(coverage, "probe", probe)
    monkeypatch.setattr(coverage, "_same_kernel", lambda *args: None)
    monkeypatch.setattr(coverage, "variants", variants)
    # That stand-in is asked for one form in each layout the matrix serves.
    monkeypatch.setattr(
        coverage,
        "_forms_of",
        lambda row: {
            name: [axes.Form("v", "c", {})]
            for name, verdict in row["layouts"].items()
            if verdict["status"] == "served"
        },
    )
    monkeypatch.setattr(coverage, "asm_caps", lambda arch: {"HasX": True})
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    for part in ("scorer", "generator", "source"):  # the profile's digest is the real one
        monkeypatch.setattr(
            coverage, f"{part}_digest", lambda *arch, part=part: found.keys.get(part, part)
        )
    monkeypatch.setattr(mx, "labels", lambda: tuple(found.mx))
    monkeypatch.setattr(mx, "_label_rows", label_rows)
    monkeypatch.setenv(mx.WORKERS_ENV, "1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")  # a probe process sets it where it is unset
    monkeypatch.setattr(stages_module, "_PRODUCED", {})
    # set_cache_dir has no undo, so monkeypatch puts its settings back after the test. No
    # cache until a test names one, whatever the environment says.
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", True)
    monkeypatch.setattr(coverage, "CACHE_READ_ONLY", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    fresh(monkeypatch)
    return found


def probed(target, times):
    """Whether the target was enumerated ``times`` times so far, each MX label included."""
    wanted = {name: times * count for name, count in PROBES.items()}
    wanted["mx"] = times * len(target.mx)
    return target.calls == wanted


def settings():
    """The cache directory and mode the process has set."""
    return coverage.CACHE_DIR, coverage._CACHE_DIR_SET, coverage.CACHE_READ_ONLY


def places(target):
    """``{name: (path, key)}`` of the entries a process finds its rows under."""
    return coverage._places(ARCH, list(target.mx))[1]


def prepared(target, monkeypatch, **options):
    """The report of the prepare step of a new process on ``target.cache``."""
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    return coverage.prepare(ARCH, **options)


def states(report):
    return {entry["name"]: entry["state"] for entry in report["entries"]}


def edited(path, change, sign=False):
    """Rewrite a cache record with ``change`` applied to it, as valid JSON with other rows.

    With ``sign`` the record states the digest of the changed rows as a writer does, in both
    fields, or with ``sign="rows"`` only where a build states it."""
    record = json.loads(path.read_text())
    change(record)
    if sign:
        record["rows_sha256"] = coverage._payload_digest(record["rows"])
    if sign is True:
        record["prepared"] = record["rows_sha256"]
    path.write_text(json.dumps(record))


def within(seconds, call):
    """What ``call`` returns, in a thread that is given ``seconds`` to answer."""
    done = []
    thread = threading.Thread(target=lambda: done.append(call()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert done, f"no answer within {seconds} s"
    return done[0]


# --- the switch -------------------------------------------------------------------------------


def test_a_cache_that_is_only_read_is_used_or_stops_and_is_never_written(
    target, tmp_path, monkeypatch
):
    rows, forms = coverage.matrix(ARCH), coverage.variant_rows(ARCH)  # no cache, so the probes run
    assert probed(target, 1)
    # What a process holds of its own probes is not the cache's. Once it only reads a cache
    # it plans from the entries, or stops, and here there is none yet.
    coverage.set_cache_dir(target.cache, read_only=True)
    for read, what in ((coverage.matrix, "problem-type matrix"), (coverage.variant_rows, "form")):
        with pytest.raises(coverage.CoverageError, match=f"holds no {what}"):
            read(ARCH)
    assert probed(target, 1) and not target.cache.exists()
    assert prepared(target, monkeypatch)["complete"] is True and probed(target, 2)
    assert kinds(target.cache) == ["matrix", "variants"]
    held = snapshot(target.cache)
    # A hit is used, so nothing is probed, and the rows are the ones that were probed.
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH) == rows and coverage.variant_rows(ARCH) == forms
    assert probed(target, 2) and snapshot(target.cache) == held
    # A miss (the entries are another source tree's) stops the reader. The error names what
    # the cache lacks, and nothing is probed or written. The rows it read a moment ago are
    # held under the key it read them with, and are not this key's.
    target.keys["source"] = "another tree"
    for read, what in ((coverage.matrix, "problem-type matrix"), (coverage.variant_rows, "form")):
        with pytest.raises(coverage.CoverageError, match=f"holds no {what}.* of {ARCH}") as stop:
            read(ARCH)
        assert str(target.cache) in str(stop.value) and "Prepare the cache again" in str(stop.value)
    assert probed(target, 2) and snapshot(target.cache) == held
    # Where the cache may be written the same miss is probed and kept. That entry is a
    # build's, not a prepare step's, so a process that only reads the cache does not take it,
    # nor the rows it probed for it a moment ago, which it still holds.
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH) == rows and coverage.variant_rows(ARCH) == forms
    assert probed(target, 3) and len(kinds(target.cache)) == 4
    held = snapshot(target.cache)
    coverage.set_cache_dir(target.cache, read_only=True)
    with pytest.raises(coverage.CoverageError, match="one that no prepare step published"):
        coverage.matrix(ARCH)
    with pytest.raises(coverage.CoverageError, match="holds no form rows"):
        coverage.variant_rows(ARCH)
    assert probed(target, 3) and snapshot(target.cache) == held
    fresh(monkeypatch)
    # A prepared entry is taken as it was published or not at all. It is not taken with the
    # keys of its rows in another order, signed again as a build signs its entry, and not
    # without the prepare step's mark.
    del target.keys["source"]
    path, key = places(target)["matrix"]
    published = path.read_bytes()

    def reordered(record):
        record["rows"] = [dict(reversed(list(row.items()))) for row in record["rows"]]

    for change, sign in ((reordered, "rows"), (lambda record: record.pop("prepared"), False)):
        path.write_bytes(published)
        edited(path, change, sign)
        left = snapshot(target.cache)
        assert coverage._cache_load(path, "matrix", key) == rows  # a build's hit
        assert coverage._prepared(path, "matrix", key) is None
        fresh(monkeypatch)
        with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
            coverage.matrix(ARCH)
        assert probed(target, 3) and snapshot(target.cache) == left
    # An entry that cannot be read at all is left as it is, like everything beside it.
    path.write_text("{not json")
    left = snapshot(target.cache)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
        coverage.matrix(ARCH)
    assert path.read_text() == "{not json" and snapshot(target.cache) == left
    assert probed(target, 3)
    # A FIFO in an entry's place does not hold the reader, as it holds a plain open.
    path.unlink()
    os.mkfifo(path)
    assert within(60, lambda: [coverage._entry(path), coverage._prepared(path, "matrix", key)]) == [
        None,
        None,
    ]
    path.unlink()
    path.write_bytes(published)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH) == rows and probed(target, 3)
    # A directory that is not there is not made, and a cache that is only read has one.
    coverage.set_cache_dir(tmp_path / "absent" / "cache", read_only=True)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
        coverage.matrix(ARCH)
    assert not (tmp_path / "absent").exists()
    with pytest.raises(ValueError, match="needs its directory"):
        coverage.set_cache_dir(None, read_only=True)
    # The switch belongs to the call, so naming a directory again without it writes again.
    coverage.set_cache_dir(tmp_path / "absent" / "cache")
    assert coverage.CACHE_READ_ONLY is False and coverage.cache_writable()
    fresh(monkeypatch)
    coverage.matrix(ARCH)
    assert kinds(tmp_path / "absent" / "cache") == ["matrix"]


def test_an_entry_is_written_where_and_as_the_settings_say_when_it_is_written(
    target, tmp_path, monkeypatch
):
    mine = tmp_path / "mine"
    coverage.set_cache_dir(mine)
    # What is set inside a ``with`` of the settings ends with it, also after an error.
    with coverage.cache_settings():
        coverage.set_cache_dir(target.cache, read_only=True)
        assert coverage._cache_dir() == target.cache and not coverage.cache_writable()
    assert settings() == (mine, True, False)
    with pytest.raises(RuntimeError), coverage.cache_settings():
        coverage.set_cache_dir(None)
        raise RuntimeError("stopped")
    assert settings() == (mine, True, False)
    # While they are pinned the settings stay as they are. A call that would change them is
    # refused where it is made, and so is the end of a ``with`` that would put others back.
    with coverage.pinned("a test holds them"):
        coverage.set_cache_dir(mine)  # as they are
        for change in (
            lambda: coverage.set_cache_dir(target.cache),
            lambda: coverage.set_cache_dir(mine, read_only=True),
            lambda: coverage.set_cache_dir(None),
        ):
            with pytest.raises(coverage.CoverageError, match="may not change now: a test holds"):
                change()
        assert settings() == (mine, True, False)
    outer = coverage.cache_settings()
    outer.__enter__()
    coverage.set_cache_dir(target.cache, read_only=True)
    with coverage.pinned("a test holds them"):
        with pytest.raises(coverage.CoverageError, match="may not change now: a test holds"):
            outer.__exit__(None, None, None)
        assert settings() == (target.cache, True, True)
    coverage.set_cache_dir(mine)  # the pin has ended
    # An entry is written under the lock that the settings are set under, so no change of the
    # directory or the mode falls between the check and the write.
    waited, write = [], schema.atomic_write

    def watched(path, data, overwrite):
        def other():
            got = coverage._CACHE_LOCK.acquire(blocking=False)
            waited.append(not got)
            if got:
                coverage._CACHE_LOCK.release()

        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        return write(path, data, overwrite=overwrite)

    monkeypatch.setattr(schema, "atomic_write", watched)
    path = mine / "matrix-entry.json"
    assert coverage._publish(path, b"{}") is True and path.read_bytes() == b"{}"
    assert waited == [True]
    monkeypatch.setattr(schema, "atomic_write", write)
    # Nothing is written where the settings changed since the entry's path was chosen, to
    # another directory or to read only.
    path.unlink()
    for change in (lambda: coverage.set_cache_dir(target.cache), None):
        if change:
            change()
        else:
            coverage.set_cache_dir(mine, read_only=True)
        assert coverage._publish(path, b"{}") is False and not path.exists()
    # The same through the stores, for a caller that chose its entry before the change.
    coverage.set_cache_dir(mine)
    rows = coverage.matrix(ARCH)
    (entry,) = mine.glob("matrix-*.json")
    key = json.loads(entry.read_text())["key"]
    entry.unlink()
    coverage.set_cache_dir(target.cache)
    coverage._cache_store(entry, "matrix", key, rows)
    monkeypatch.setattr(mx, "_cache_file", lambda arch, label: (mine / "mx-entry.json", key))
    mx._store(ARCH, LABEL, [], {})
    assert not list(mine.iterdir()) and not target.cache.exists()
    coverage._cache_store(target.cache / entry.name, "matrix", key, rows)  # where it is set
    assert kinds(target.cache) == ["matrix"]


def test_the_operand_memory_setting_is_part_of_the_key(target, monkeypatch):
    """A probe without a usable operand budget answers "gap", so rows probed under one setting
    are not another's."""
    assert prepared(target, monkeypatch)["complete"] is True
    held = snapshot(target.cache)
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    rows = coverage.matrix(ARCH)
    probes = dict(target.calls)
    # Under another setting, or none, the entries are no hit. A process that only reads the
    # cache stops, and the directory is unchanged.
    for setting in (str(8 << 30), None):
        if setting is None:
            monkeypatch.delenv(shapes.MEMORY_SETTING)
        else:
            monkeypatch.setenv(shapes.MEMORY_SETTING, setting)
        with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
            coverage.matrix(ARCH)
        assert target.calls == probes and snapshot(target.cache) == held, setting
    monkeypatch.setenv(shapes.MEMORY_SETTING, str(16 << 30))  # the setting of the entries
    assert coverage.matrix(ARCH) == rows and target.calls == probes
    # A build that writes its cache probes under the other setting and keeps the rows under
    # a key of their own.
    monkeypatch.setenv(shapes.MEMORY_SETTING, str(8 << 30))
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH) == rows
    assert target.calls["types"] == probes["types"] + PROBES["types"]
    assert kinds(target.cache) == ["matrix", "matrix", "variants"]


@needs_generator
def test_the_mx_cases_follow_the_switch(target, monkeypatch):
    target.mx[LABEL] = mx_cases()
    assert prepared(target, monkeypatch)["complete"] is True and target.calls["mx"] == 1
    assert kinds(target.cache) == ["matrix", "mx", "variants"]
    held = snapshot(target.cache)
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    found = mx.matrix(ARCH)
    assert found == {LABEL: target.mx[LABEL]} and target.calls["mx"] == 1  # read, not probed
    # Such a process keeps the cases under the directory and the key it read them with, and
    # nowhere else.
    assert coverage.mx_matrix(ARCH) == found and not coverage._MX and target.calls["mx"] == 1
    # A prepared record holds no tool failure. One that is given an error row and signed
    # again in both fields is a hit for a build and none for a process that only reads.
    path, key = places(target)[f"mx {LABEL}"]
    published = path.read_bytes()

    def failed(record):
        record["rows"][0][1] = "error"
        record["rows_sha256"] = record["prepared"] = mx._digest(*mx._unpack(record))

    edited(path, failed)
    assert mx._read(path, key, LABEL) is not None and mx._read(path, key, LABEL, True) is None
    fresh(monkeypatch)
    for read in (mx.matrix, coverage.mx_matrix):
        with pytest.raises(coverage.CoverageError, match=f"holds no MX cases of {LABEL}"):
            read(ARCH)
    path.write_bytes(published)
    held = snapshot(target.cache)
    # A miss stops the reader, which names the types the cache is short of.
    target.keys["generator"] = "another generator"
    target.mx.update({name: ([], {}) for name in ("c", "d", "e")})
    fresh(monkeypatch)
    short = f"holds no MX cases of {LABEL}, c, d and 1 more types of {ARCH}"
    with pytest.raises(coverage.CoverageError, match=short):
        mx.matrix(ARCH)
    assert target.calls["mx"] == 1 and snapshot(target.cache) == held
    # A record that a build stored is no prepare step's. A build that writes the cache uses
    # it, a process that only reads the cache does not.
    for name in ("c", "d", "e"):
        del target.mx[name]
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    assert mx.matrix(ARCH) == found and target.calls["mx"] == 2  # probed and stored
    fresh(monkeypatch)
    assert mx.matrix(ARCH) == found and target.calls["mx"] == 2  # a hit
    held = snapshot(target.cache)
    coverage.set_cache_dir(target.cache, read_only=True)  # the rows are still in its memory
    for read in (mx.matrix, coverage.mx_matrix):
        with pytest.raises(coverage.CoverageError, match=f"holds no MX cases of {LABEL} of {ARCH}"):
            read(ARCH)
    assert target.calls["mx"] == 2 and snapshot(target.cache) == held
    # The probe processes of a larger listing store their own label's rows where the cache
    # may be written. A prepare step gives them no cache. It keeps their records itself and
    # publishes them once every probe has answered.
    handed = []

    def pooled(arch, label, cache_dir, rules):
        handed.append(cache_dir)
        return copy.deepcopy(target.mx[label]), None

    monkeypatch.setattr(mx, "ProcessPoolExecutor", fakes.Pool)
    monkeypatch.setattr(fakes.Pool, "worker", pooled)
    target.mx.update({name: ([], {}) for name in ("c", "d")})
    target.keys["generator"] = "a third generator"
    report = prepared(target, monkeypatch, mx_workers=2)
    assert handed == [None] * 3 and report["complete"] is True
    assert [states(report)[f"mx {name}"] for name in (LABEL, "c", "d")] == ["written"] * 3
    target.keys["generator"] = "a fourth generator"
    fresh(monkeypatch)
    assert list(mx.matrix(ARCH, workers=2)) == [LABEL, "c", "d"]
    assert handed[3:] == [target.cache] * 3
    # Such a process, given none, stores nothing, whatever cache its environment names.
    monkeypatch.setenv(coverage.CACHE_ENV, str(target.cache))
    held = snapshot(target.cache)
    fresh(monkeypatch)
    assert mx._pooled(ARCH, LABEL, None, None) == (target.mx[LABEL], None)
    assert snapshot(target.cache) == held


@needs_generator
def test_an_mx_entry_is_used_only_as_the_rows_that_were_probed(target, monkeypatch):
    """The record of a type's MX cases carries the digest of the rows as they were probed,
    in the cache's own encoding. An entry that would read back otherwise is never written,
    and one that was changed since is a miss."""
    coverage.set_cache_dir(target.cache)
    # The record is plain JSON, where a tuple reads back as a list, so such rows are not stored.
    target.mx[LABEL] = mx_cases(quotes=("a rule", "its source"))
    assert mx.matrix(ARCH)[LABEL] == target.mx[LABEL] and not target.cache.exists()
    target.mx[LABEL] = mx_library()
    fresh(monkeypatch)
    found = mx.matrix(ARCH)
    (entry,) = target.cache.iterdir()
    assert json.loads(entry.read_text())["rows_sha256"] == mx._digest(*target.mx[LABEL])
    fresh(monkeypatch)
    assert mx.matrix(ARCH) == found and target.calls["mx"] == 2  # a hit
    # Still one JSON object of this key and label, without the case that needs a library, so
    # a build would plan a job without it. The digest is not the rows', so the type is probed
    # again, and the entry replaced.
    stored = entry.read_bytes()
    edited(entry, lambda record: record["rows"].pop())
    assert len(mx._unpack(json.loads(entry.read_text()))[0]) == 1 and mx._load(ARCH, LABEL) is None
    fresh(monkeypatch)
    assert mx.matrix(ARCH) == found and target.calls["mx"] == 3
    assert entry.read_bytes() == stored and len(mx.plans(mx.matrix(ARCH))) == 1
    # A record without the digest is a miss too, and so is one whose reason was reworded.
    for change in (
        lambda record: record.pop("rows_sha256"),
        lambda record: record["rows"][0].__setitem__(3, "another reason"),
    ):
        entry.write_bytes(stored)
        assert mx._load(ARCH, LABEL) == found[LABEL]
        edited(entry, change)
        assert mx._load(ARCH, LABEL) is None


# --- the prepare step -------------------------------------------------------------------------


@needs_generator
def test_prepare_fills_the_cache_once_and_checks_what_a_reader_finds(target, monkeypatch):
    target.mx[LABEL] = mx_library()
    report = prepared(target, monkeypatch)
    assert probed(target, 1) and report["complete"] is True
    assert report["arch"] == ARCH and report["directory"] == str(target.cache)
    assert states(report) == dict.fromkeys(("matrix", "variants", f"mx {LABEL}"), "written")
    assert [entry["rows"] for entry in report["entries"]] == [1, 1, 2]
    assert sorted(entry["file"] for entry in report["entries"]) == sorted(
        path.name for path in target.cache.iterdir()
    )
    assert kinds(target.cache) == ["matrix", "mx", "variants"]
    assert settings() == (target.cache, True, False) and coverage.cache_writable()
    # Each entry carries the prepare step's mark, the digest of its rows as they were probed.
    for name, (path, _) in places(target).items():
        record = json.loads(path.read_text())
        if name.startswith("mx "):
            assert record["prepared"] == record["rows_sha256"] == mx._digest(*target.mx[LABEL])
        else:
            assert record["prepared"] == coverage._payload_digest(record["rows"])
    # Prepared again by another process, nothing is probed and nothing is written.
    held = snapshot(target.cache)
    again = prepared(target, monkeypatch)
    assert probed(target, 1) and again["complete"] is True
    assert set(states(again).values()) == {"kept"} and snapshot(target.cache) == held
    # Not again in the process that prepared, whatever it holds in memory, because what is
    # published is what one process probed under one key.
    with pytest.raises(coverage.CoverageError, match="in a new process"):
        coverage.prepare(ARCH)
    # It writes, so a cache that is only read, or none, cannot be prepared.
    coverage.set_cache_dir(target.cache, read_only=True)
    with pytest.raises(coverage.CoverageError, match="that this process may write"):
        coverage.prepare(ARCH)
    coverage.set_cache_dir(None)
    with pytest.raises(coverage.CoverageError, match="that this process may write"):
        coverage.prepare(ARCH)
    assert probed(target, 1) and snapshot(target.cache) == held
    # What a build stored is not a prepare step's entry. It is probed again and replaced by
    # one with the mark, the same record otherwise.
    target.keys["source"] = "another tree"
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    coverage.matrix(ARCH), coverage.variant_rows(ARCH), mx.matrix(ARCH)
    assert probed(target, 2) and len(kinds(target.cache)) == 6
    stored = {name: json.loads(path.read_text()) for name, (path, _) in places(target).items()}
    report = prepared(target, monkeypatch)
    assert probed(target, 3) and report["complete"] is True
    assert set(states(report).values()) == {"written"} and len(kinds(target.cache)) == 6
    marks = {}
    for name, (path, _) in places(target).items():  # the matrix first
        record = json.loads(path.read_text())
        marks[name] = record.pop("prepared")
        assert "prepared" not in stored[name] and marks[name]
        if name == "variants":  # the form rows also name the matrix they go with
            assert record.pop("matrix") == marks["matrix"]
        assert record == stored[name], name


@needs_generator
def test_prepare_publishes_no_rows_that_hold_a_tool_failure(target, monkeypatch):
    # MX verdicts that would not read back as probed (a tuple) are not published; nor is a
    # tool failure among them, which is no fact about the target.
    for cases, state in (
        (mx_cases(quotes=("a rule", "its source")), "missing"),
        (mx_cases("error"), "failed"),
    ):
        target.mx[LABEL] = cases
        report = prepared(target, monkeypatch)
        assert report["complete"] is False and states(report)[f"mx {LABEL}"] == state
        assert kinds(target.cache) == ["matrix", "variants"]
    assert states(report) == {"matrix": "kept", "variants": "kept", f"mx {LABEL}": "failed"}
    # With verdicts that survive, the same cache becomes complete.
    target.mx[LABEL] = mx_cases()
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and states(report)[f"mx {LABEL}"] == "written"
    # A matrix with a tool failure is not published, because every reader would keep the
    # failure after the tool has recovered. Nor are the form rows probed from it, which lack
    # the layouts it did not serve.
    target.keys["source"] = "another tree"
    target.verdicts["TT"] = FAILED
    before = snapshot(target.cache)
    report = prepared(target, monkeypatch)
    assert report["complete"] is False
    assert states(report) == {"matrix": "failed", "variants": "failed", f"mx {LABEL}": "written"}
    assert kinds(target.cache) == ["matrix", "mx", "mx", "variants"]
    assert {name: held for name, held in snapshot(target.cache).items() if name in before} == before
    # A build that writes the cache keeps both. The prepare step takes neither of them,
    # removes neither and probes again.
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    failing, lacking = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    assert failing[0]["status"] == "error" and "TT" not in lacking[0]["layouts"]
    left, probes = snapshot(target.cache), dict(target.calls)
    report = prepared(target, monkeypatch)
    assert states(report) == {"matrix": "failed", "variants": "failed", f"mx {LABEL}": "kept"}
    assert target.calls == dict(
        probes, types=probes["types"] + PROBES["types"], forms=probes["forms"] + 1
    )
    assert snapshot(target.cache) == left
    # Once the tool recovers, both are probed again and take the place of what the build
    # left, in one call. No form rows of the failed matrix stay beside the new one.
    target.verdicts.clear()
    report = prepared(target, monkeypatch)
    assert report["complete"] is True
    assert states(report) == {"matrix": "written", "variants": "written", f"mx {LABEL}": "kept"}
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH)[0]["status"] == "served"
    assert "TT" in coverage.variant_rows(ARCH)[0]["layouts"]
    # The same where the failed matrix is removed and only its form rows are left. They lack
    # the layout it did not serve, and are not taken beside the new matrix.
    target.keys["source"] = "a tree of the same failure"
    target.verdicts["TT"] = FAILED
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    failing, lacking = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    assert failing[0]["status"] == "error" and "TT" not in lacking[0]["layouts"]
    places(target)["matrix"][0].unlink()
    target.verdicts.clear()
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    assert "TT" in coverage.variant_rows(ARCH)[0]["layouts"]
    # Form rows go with the matrix they were probed from. Their record names its mark, and
    # they are taken beside that matrix only. Here a prepare step published both for a
    # target that did not serve NN (a fact, no failure); the matrix is lost, a build leaves a
    # failed one in its place, and the target serves NN when the cache is prepared again.
    # The form rows of the first matrix are marked, well-formed and of this key, and lack NN.
    target.keys["source"] = "a tree with a gap"
    target.verdicts["NN"] = {"status": "gap", "served": False, "reason": "no kernel"}
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    spots = places(target)
    first, old = (json.loads(spots[name][0].read_text()) for name in ("matrix", "variants"))
    assert old["matrix"] == first["prepared"] and "NN" not in old["rows"][0]["layouts"]
    spots["matrix"][0].unlink()
    target.verdicts["NN"] = FAILED
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH)[0]["status"] == "error"  # the build's entry in its place
    target.verdicts.clear()
    report = prepared(target, monkeypatch)
    assert report["complete"] is True
    assert states(report) == {"matrix": "written", "variants": "written", f"mx {LABEL}": "kept"}
    second, new = (json.loads(spots[name][0].read_text()) for name in ("matrix", "variants"))
    assert new["matrix"] == second["prepared"] != first["prepared"]
    assert sorted(new["rows"][0]["layouts"]) == sorted(fakes.LAYOUTS)
    # A process that only reads the cache holds the two to the same rule. Form rows that
    # name another matrix than the one it plans from are none it can use.
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    assert sorted(coverage.variant_rows(ARCH)[0]["layouts"]) == sorted(fakes.LAYOUTS)

    def beside(matrix):
        """The form rows as a reader takes them that plans from the matrix of the record
        ``matrix`` (its mark and its rows), or from none."""
        bound = matrix and (matrix["prepared"], coverage._decode(matrix["rows"]))
        return coverage._prepared(spots["variants"][0], "variants", spots["variants"][1], bound)

    published = spots["variants"][0].read_bytes()
    edited(spots["variants"][0], lambda record: record.update(matrix=first["prepared"]))
    assert beside(second) is None
    edited(spots["variants"][0], lambda record: record.pop("matrix"))
    assert beside(second) is None and beside(None) is None
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="holds no form rows"):
        coverage.variant_rows(ARCH)
    spots["variants"][0].write_bytes(published)
    assert beside(second) is not None and beside(first) is None
    # A form whose probe the toolchain failed, or whose probe process died, is "unresolved"
    # like a search that found no kernel. Such form rows are not published either, and an
    # entry that holds one is not taken, whatever its digests say.
    for number, reason in enumerate(("toolchain: the assembler did not start", coverage._DIED)):
        target.keys["source"] = f"tree {number}"
        target.reasons["NT"] = reason
        report = prepared(target, monkeypatch)
        assert report["complete"] is False
        assert states(report) == {
            "matrix": "written",
            "variants": "failed",
            f"mx {LABEL}": "written",
        }
        del target.reasons["NT"]
        report = prepared(target, monkeypatch)
        assert report["complete"] is True
        assert states(report) == {"matrix": "kept", "variants": "written", f"mx {LABEL}": "kept"}
        path, key = places(target)["variants"]
        published = path.read_bytes()
        matrix = json.loads(places(target)["matrix"][0].read_text())
        bound = (matrix["prepared"], coverage._decode(matrix["rows"]))
        assert coverage._prepared(path, "variants", key, bound) is not None
        edited(path, lambda record: record["rows"][0]["reasons"].update(NT=reason), sign=True)
        assert coverage._cache_load(path, "variants", key) is not None  # well-formed rows
        assert coverage._prepared(path, "variants", key, bound) is None
        path.write_bytes(published)
    # An entry that was changed since it was published is probed again and replaced.
    probes = dict(target.calls)
    edited(places(target)[f"mx {LABEL}"][0], lambda record: record["rows"].pop())
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and target.calls == dict(probes, mx=probes["mx"] + 1)
    assert states(report) == {"matrix": "kept", "variants": "kept", f"mx {LABEL}": "written"}


def test_prepare_publishes_nothing_of_a_run_in_which_the_guard_refused_a_read(
    target, tmp_path, monkeypatch
):
    library = tmp_path / "denied" / "library.yaml"
    library.parent.mkdir()
    library.write_text("Solutions: []\n")
    target.mx[LABEL] = ([], {})

    def denied():
        try:  # as a probe does, the stand-in turns the refusal into its answer
            open(library).close()
        except PermissionError:
            pass

    def reads(arch, label):
        denied()
        mx._LIBRARY[STAGE] = {"generation": {"status": "blocked"}}
        return copy.deepcopy(target.mx[label])

    monkeypatch.setattr(mx, "_label_rows", reads)
    coverage.set_cache_dir(target.cache)
    with fakes.session(tmp_path) as active:
        with pytest.raises(coverage.CoverageError, match="refused a read while") as refused:
            coverage.prepare(ARCH)
    assert str(library) in str(refused.value) and "nothing is published" in str(refused.value)
    assert [violation["path"] for violation in active.violations] == [str(library)]
    # The types and the forms were probed cleanly before the refusal. Nothing was written
    # all the same, and what the process kept of the architecture's probes is forgotten, so
    # that no later build of this process plans from a refusal.
    assert target.calls["types"] == PROBES["types"] and not target.cache.exists()
    assert ARCH not in mx._MATRIX and STAGE not in mx._LIBRARY
    assert all(ARCH not in memo for memo in (coverage._MATRIX, coverage._VARIANTS, coverage._MX))
    assert coverage.cache_writable()
    # Not again in this process, because what is published is what one process probed.
    monkeypatch.setattr(mx, "_label_rows", lambda arch, label: copy.deepcopy(target.mx[label]))
    with pytest.raises(coverage.CoverageError, match="in a new process"):
        coverage.prepare(ARCH)
    assert not target.cache.exists()
    # A new process, without the refusal, probes everything and publishes it.
    with fakes.session(tmp_path) as active:
        report = prepared(target, monkeypatch)
    assert report["complete"] is True and active.violations == []
    assert set(states(report).values()) == {"written"}
    assert target.calls["types"] == 2 * PROBES["types"]
    held = snapshot(target.cache)
    # A read refused after the last probe, while the key is computed once more, counts too,
    # because the guard is asked last.
    late, again = [], coverage._places

    def scorer(arch):
        if late:
            denied()
        return target.keys.get("scorer", "scorer")

    def once_more(arch, labels, fresh=False):
        late.append(arch)
        return again(arch, labels, fresh)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    monkeypatch.setattr(coverage, "_places", once_more)
    target.keys["source"] = "another tree"
    with fakes.session(tmp_path):
        with pytest.raises(coverage.CoverageError, match="refused a read while") as refused:
            prepared(target, monkeypatch)
    assert late == [ARCH] and str(library) in str(refused.value)
    assert snapshot(target.cache) == held
    assert ARCH not in coverage._MATRIX and ARCH not in mx._MATRIX  # forgotten here too
    # That was the last read which decides what is published. From the moment the key was
    # computed again to the first write the step reads nothing. It compares what it holds in
    # memory, whether it probed the rows (a new tree) or read them (the entries that are there).
    monkeypatch.setattr(coverage, "scorer_digest", lambda arch: target.keys.get("scorer", "scorer"))
    taken, publish = coverage._prepared, coverage._publish
    counted = []

    def noted(step, function):
        """``function``, noting how many accesses the guard has checked once the key is
        computed, and before an entry is written or read back."""

        def run(*arguments, **options):
            if step != "key":
                counted.append((step, guard.active().events))
            found = function(*arguments, **options)
            if step == "key":
                counted.append((step, guard.active().events))
            return found

        return run

    monkeypatch.setattr(coverage, "_places", noted("key", again))
    monkeypatch.setattr(coverage, "_publish", noted("write", publish))
    monkeypatch.setattr(coverage, "_prepared", noted("read back", taken))
    with fakes.session(tmp_path):
        report = prepared(target, monkeypatch)
        assert report["complete"] is True and set(states(report).values()) == {"written"}
        assert [step for step, _ in counted] == ["key", *["write"] * 3, *["read back"] * 2]
        assert counted[0][1] == counted[1][1] < counted[2][1]
        del target.keys["source"]
        counted.clear()
        report = prepared(target, monkeypatch)
        assert report["complete"] is True and set(states(report).values()) == {"kept"}
        assert [step for step, _ in counted] == ["key", "read back", "read back"]
        assert counted[0][1] == counted[1][1] < counted[2][1]
    for name, function in (("_places", again), ("_publish", publish), ("_prepared", taken)):
        monkeypatch.setattr(coverage, name, function)
    held = snapshot(target.cache)
    # A read refused later, while the entries are written and read back, is reported too.
    # Those entries stay, being as probed; what the process kept of the probes does not.

    def taking(path, kind, key, bound=None):
        if late and kind == "matrix":
            denied()
        return taken(path, kind, key, bound)

    def publishing(path, data):
        late.append(path)  # from the first entry on, the matrix is read with a refusal
        return publish(path, data)

    monkeypatch.setattr(coverage, "_prepared", taking)
    monkeypatch.setattr(coverage, "_publish", publishing)
    target.keys["source"] = "a third tree"
    late.clear()
    with fakes.session(tmp_path):
        with pytest.raises(coverage.CoverageError, match="published and read back") as refused:
            prepared(target, monkeypatch)
    assert str(library) in str(refused.value) and len(kinds(target.cache)) == 9
    assert {name: at for name, at in snapshot(target.cache).items() if name in held} == held
    assert ARCH not in coverage._MATRIX and ARCH not in mx._MATRIX
    monkeypatch.setattr(coverage, "_prepared", taken)
    monkeypatch.setattr(coverage, "_publish", publish)
    held = snapshot(target.cache)

    # Among the probe processes of a larger listing, one that fails does not take what the
    # others refused with it. The step hears each of them out, so that a refusal of another
    # is in its guard's record, and then fails as the first one did.
    class Futures(fakes.Pool):
        def submit(self, function, *args):
            future = Future()
            try:
                future.set_result(Futures.worker(*args))
            except Exception as error:  # as the future of a process that failed
                future.set_exception(error)
            return future

    def pooled(arch, label, cache_dir, rules):
        if label == LABEL:
            raise RuntimeError("the probe process of the first type died")
        refusals = [{"event": "open", "path": str(library), "reason": "denied"}]
        audit = {"violations": refusals if label == "c" else [], "accessed": {}}
        return copy.deepcopy(target.mx[label]), audit

    monkeypatch.setattr(mx, "ProcessPoolExecutor", Futures)
    monkeypatch.setattr(Futures, "worker", pooled)
    target.mx.update({name: ([], {}) for name in ("c", "d")})
    target.keys["source"] = "a fourth tree"
    with fakes.session(tmp_path) as active:
        with pytest.raises(RuntimeError, match="the first type died"):
            prepared(target, monkeypatch, mx_workers=2)
    assert [violation["path"] for violation in active.violations] == [str(library)]
    assert snapshot(target.cache) == held and ARCH not in mx._MATRIX
    for name in ("c", "d"):
        del target.mx[name]
    # What a process kept of the architecture before is not used. The step drops it, the
    # toolchain's answers with it, and probes as a new process does.
    asked = []

    @functools.lru_cache(maxsize=None)
    def toolchain(arch):
        asked.append(arch)
        return {"assembler": "of another installation"}

    monkeypatch.setattr(oracle, "toolchain", toolchain)
    fresh(monkeypatch)
    oracle.toolchain(ARCH)
    stale = ((mx, "_LIBRARY", STAGE), (mx, "_NATIVE", ARCH), (mx, "_SCALED", (ARCH, "S", 32)))
    for module, name, key in (*stale, (coverage, "_SCORER", ARCH), (coverage, "_MATRIX", ARCH)):
        monkeypatch.setitem(getattr(module, name), key, {"status": "blocked"})
    target.keys["source"] = "a fifth tree"
    probes = dict(target.calls)
    coverage.set_cache_dir(target.cache)
    report = coverage.prepare(ARCH)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    assert target.calls == {  # the types and the forms; the MX stand-in of this test counts none
        name: count + PROBES.get(name, 0) for name, count in probes.items()
    }
    assert oracle.toolchain.cache_info().currsize == 0 and asked == [ARCH]
    assert STAGE not in mx._LIBRARY and ARCH not in mx._NATIVE and ARCH not in coverage._SCORER
    assert coverage.matrix(ARCH)[0]["status"] == "served"  # the rows it probed, not the stale ones


@needs_generator
def test_prepare_publishes_the_rows_it_probed_under_the_key_it_started_with(
    target, tmp_path, monkeypatch
):
    # A second type, probed after the first. It is no type of this target's table, so it
    # has no case of its own to answer. A record holds the cases of its own type only.
    target.mx.update({LABEL: mx_library(), "c": ([], {})})
    heard = []

    def meddles(line):
        heard.append(line)
        if line == f"checking TensileLite support for the MX cases of c on {ARCH}":
            # While the second type is probed, another caller takes the first type's rows
            # from the process's memory and drops the case with a library; and a second
            # prepare step is asked for.
            mx.matrix(ARCH, only=[LABEL])[LABEL][0].pop()
            with pytest.raises(coverage.CoverageError, match="another prepare step runs"):
                coverage.prepare(ARCH)

    # What the process holds is not what was probed, so nothing is published. The record
    # of the first type was kept before its rows could be reached, so a step that is left
    # alone publishes it as probed.
    with pytest.raises(coverage.CoverageError, match="were changed in this process") as stopped:
        prepared(target, monkeypatch, progress=meddles)
    assert f"mx {LABEL}" in str(stopped.value) and not target.cache.exists()
    assert f"checking TensileLite support for the MX cases of c on {ARCH}" in heard
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    path, key = places(target)[f"mx {LABEL}"]
    assert mx._read(path, key, LABEL, True) == target.mx[LABEL]
    held = snapshot(target.cache)
    # The same where the types are probed in processes of their own.
    monkeypatch.setattr(mx, "ProcessPoolExecutor", fakes.Pool)
    monkeypatch.setattr(
        fakes.Pool, "worker", lambda arch, label, *_: (copy.deepcopy(target.mx[label]), None)
    )
    target.mx["d"] = ([], {})
    target.keys["source"] = "another tree"

    def meddles(line):
        if line == f"checked TensileLite support for the MX cases of c on {ARCH} (2 of 3)":
            mx.matrix(ARCH, only=[LABEL])[LABEL][0].pop()

    with pytest.raises(coverage.CoverageError, match="were changed in this process"):
        prepared(target, monkeypatch, progress=meddles, mx_workers=2)
    assert snapshot(target.cache) == held

    # The matrix this process holds is what the forms are probed from. Changed while they
    # are probed, it stops the publication, whether it was probed in this call or read from
    # the cache, because the form rows would not be the ones of the matrix that is published.
    def spoils(line):
        if line == f"checking the problem-type variants of every supported data type on {ARCH}":
            coverage.matrix(ARCH)[0]["layouts"].pop("TT")

    for read in (False, True):
        target.keys["source"] = f"tree {read}"
        if read:  # the matrix is in the cache, the form rows are not
            assert prepared(target, monkeypatch)["complete"] is True
            places(target)["variants"][0].unlink()
        held = snapshot(target.cache)
        with pytest.raises(coverage.CoverageError, match="were changed in this process") as stopped:
            prepared(target, monkeypatch, progress=spoils)
        assert "(matrix)" in str(stopped.value) and snapshot(target.cache) == held
    # Changed and put back before the step looks, the same change reaches nothing. The forms
    # are probed from the step's own copy of the matrix record, as it was probed or read, not
    # from the rows another caller can reach meanwhile.
    borrowed, probe_forms = {}, coverage.variants

    def borrows(line):
        if line == f"checking the problem-type variants of every supported data type on {ARCH}":
            borrowed["TT"] = coverage.matrix(ARCH)[0]["layouts"].pop("TT")

    def returning(arch, rows, workers=1, progress=None):
        found = probe_forms(arch, rows, workers, progress)
        if borrowed:  # as it was, once the forms are probed
            coverage.matrix(arch)[0]["layouts"]["TT"] = borrowed.pop("TT")
        return found

    monkeypatch.setattr(coverage, "variants", returning)
    for read in (False, True):
        target.keys["source"] = f"borrowed tree {read}"
        if read:
            assert prepared(target, monkeypatch)["complete"] is True
            places(target)["variants"][0].unlink()
        report = prepared(target, monkeypatch, progress=borrows)
        assert report["complete"] is True and not borrowed
        assert (states(report)["matrix"], states(report)["variants"]) == (
            "kept" if read else "written",
            "written",
        )
        spots = places(target)
        matrix, forms = (json.loads(spots[name][0].read_text()) for name in ("matrix", "variants"))
        assert sorted(forms["rows"][0]["layouts"]) == sorted(fakes.LAYOUTS)
        assert forms["matrix"] == matrix["prepared"]  # the record names the matrix it goes with
    monkeypatch.setattr(coverage, "variants", probe_forms)
    held = snapshot(target.cache)
    # No other thread of the process writes the cache while the step probes. One that asks
    # for a type's MX cases meanwhile probes them for itself and stores nothing. Those are
    # not the step's rows, so it publishes none of them and says that the entry is missing.
    target.keys["source"] = "a tree of two threads"
    seen, probes = [], dict(target.calls)

    def asks(line):
        if line == f"checking the problem-type variants of every supported data type on {ARCH}":

            def other():
                mx.matrix(ARCH, only=["c"])
                seen.append((coverage.cache_writable(), snapshot(target.cache) == held))

            thread = threading.Thread(target=other)
            thread.start()
            thread.join()

    report = prepared(target, monkeypatch, progress=asks)
    assert seen == [(False, True)] and report["complete"] is False
    assert states(report) == {
        "matrix": "written",
        "variants": "written",
        f"mx {LABEL}": "written",
        "mx c": "missing",
        "mx d": "written",
    }
    assert target.calls["mx"] == probes["mx"] + 3  # each type once, c by the other thread
    report = prepared(target, monkeypatch)  # the step of a new process probes c and publishes it
    assert report["complete"] is True and states(report)["mx c"] == "written"
    assert all(json.loads(spot.read_text())["prepared"] for spot, _ in places(target).values())
    held = snapshot(target.cache)
    # The key is computed again from the files once the probes have ended, not taken from
    # what the process kept of them, so a tree that changed meanwhile stops the publication.
    tree, plain = ["a tree"], coverage.source_digest

    @functools.lru_cache(maxsize=None)
    def kept_digest():
        return tree[0]

    def edits(line):
        if line == f"checking TensileLite support for the MX cases of c on {ARCH}":
            tree[0] = "the tree, edited"
            assert coverage.source_digest() == "a tree"  # what the process kept of it

    monkeypatch.setattr(coverage, "source_digest", kept_digest)
    with pytest.raises(coverage.CoverageError, match="cache key .* changed while it was probed"):
        prepared(target, monkeypatch, progress=edits)
    assert tree == ["the tree, edited"] and snapshot(target.cache) == held
    monkeypatch.setattr(coverage, "source_digest", plain)
    # A cache that lies inside what its key is computed from changes that key once its
    # entries are there. No reader would find them, and the step says so.
    inside, plain = tmp_path / "generator" / "cache", coverage.generator_digest

    def listing():  # as the digest of a tree that holds the cache directory
        return ",".join(sorted(entry.name for entry in inside.glob("*.json"))) or "no file yet"

    monkeypatch.setattr(coverage, "generator_digest", listing)
    coverage.set_cache_dir(inside)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="is another one now that its") as moved:
        coverage.prepare(ARCH)
    assert str(inside) in str(moved.value) and len(kinds(inside)) == 5
    monkeypatch.setattr(coverage, "generator_digest", plain)
    assert snapshot(target.cache) == held
    # The form owners are part of the form rows' key. Registered while the MX cases are
    # probed, an owner stops the publication, because the form rows were listed without it.
    target.keys["source"] = "a third tree"

    def registers(line):
        if line == f"checking TensileLite support for the MX cases of c on {ARCH}":
            monkeypatch.setitem(axes.OWNERS, "late", lambda label, layout: [])

    with pytest.raises(coverage.CoverageError, match="form owners .* changed while it was probed"):
        prepared(target, monkeypatch, progress=registers)
    monkeypatch.delitem(axes.OWNERS, "late")
    assert snapshot(target.cache) == held
    # The cache settings are held while the step runs. A call that would change them, to
    # read only or to another directory, is refused where it is made, and nothing is published.
    elsewhere = tmp_path / "elsewhere"
    for change in (
        lambda: coverage.set_cache_dir(target.cache, read_only=True),
        lambda: coverage.set_cache_dir(elsewhere),
    ):

        def switches(line, change=change):
            if line == f"checking TensileLite support for the MX cases of d on {ARCH}":
                change()

        with pytest.raises(coverage.CoverageError, match="may not change now: a prepare step"):
            prepared(target, monkeypatch, progress=switches)
        assert snapshot(target.cache) == held and not elsewhere.exists()
        assert settings() == (target.cache, True, False)
    # A cache that the environment names is still the one it names once the probes have
    # ended, or nothing is published.
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(target.cache))
    fresh(monkeypatch)

    def renames(line):
        if line == f"checking TensileLite support for the MX cases of d on {ARCH}":
            monkeypatch.setenv(coverage.CACHE_ENV, str(elsewhere))

    with pytest.raises(coverage.CoverageError, match="the cache settings changed"):
        coverage.prepare(ARCH, progress=renames)
    assert snapshot(target.cache) == held and not elsewhere.exists()
    monkeypatch.delenv(coverage.CACHE_ENV)
    # An entry that cannot be written is missing, and the form rows are not published
    # without the matrix they were probed from.
    publish = coverage._publish

    def fails(path, data):
        if path.name.startswith("matrix-"):
            raise OSError("no space left on the device")
        return publish(path, data)

    monkeypatch.setattr(coverage, "_publish", fails)
    report = prepared(target, monkeypatch)
    assert report["complete"] is False and states(report) == {
        "matrix": "missing",
        "variants": "missing",
        f"mx {LABEL}": "written",
        "mx c": "written",
        "mx d": "written",
    }


def test_prepare_probes_the_mx_cases_in_no_more_processes_than_a_build(target, monkeypatch):
    """A build probes the MX cases in a third of the CPUs unless it is told a count. The
    prepare step's own default follows the CPUs it may use. For the MX cases it takes the
    smaller of the two, so it starts their probe processes only where a build would."""
    asked, matrix = [], mx.matrix

    def counted(arch, only=None, progress=None, workers=None):
        asked.append(workers)
        return matrix(arch, only, progress, workers)

    monkeypatch.setattr(mx, "matrix", counted)
    monkeypatch.setenv(mx.WORKERS_ENV, "3")
    assert prepared(target, monkeypatch)["complete"] is True  # the types and the forms are kept
    for options in ({"workers": 8}, {"workers": 2}, {"workers": 8, "mx_workers": 5}):
        assert prepared(target, monkeypatch, **options)["complete"] is True
    monkeypatch.delenv(mx.WORKERS_ENV)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)  # a build's default there is no process
    assert prepared(target, monkeypatch, workers=8)["complete"] is True
    assert asked == [1, 3, 2, 5, 1] and probed(target, 1)


# --- the driver's command line ----------------------------------------------------------------


def run(*arguments):
    return driver.main(["--arch", ARCH, *map(str, arguments)])


@needs_generator
def test_the_driver_prepares_the_cache_and_builds_nothing(target, tmp_path, monkeypatch, capsys):
    def build(*arguments, **options):
        raise AssertionError("the prepare step built a job")

    monkeypatch.setattr(driver, "build_all", build)
    target.mx[LABEL] = mx_cases()
    before = settings()
    assert run("--coverage-cache", target.cache, "--prepare", "--workers", 1) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[-4] == f"PREPARED: {ARCH} in {target.cache}: 3 entries (3 written)"
    listed = [
        re.fullmatch(r"  written  ((matrix|variants|mx)-[\w.+-]+\.json): 1 (.*)", line)
        for line in said[-3:]
    ]
    assert [found[3] for found in listed] == ["problem types", "form rows", f"MX cases of {LABEL}"]
    assert sorted(found[1] for found in listed) == sorted(p.name for p in target.cache.iterdir())
    assert kinds(target.cache) == ["matrix", "mx", "variants"] and probed(target, 1)
    assert [path.name for path in tmp_path.iterdir()] == ["plan"]  # nothing beside the cache
    # The cache was the command's, so the process has the settings it had before.
    assert guard.active() is None and settings() == before
    # Again as another process, every entry is there and the command says so.
    held = snapshot(target.cache)
    fresh(monkeypatch)
    assert run("--coverage-cache", target.cache, "--prepare", "--workers", 1) == 0
    assert f"{target.cache}: 3 entries (3 kept)" in capsys.readouterr().out
    assert probed(target, 1) and snapshot(target.cache) == held
    # The cache may be the one the environment names.
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "named" / "cache"))
    fresh(monkeypatch)
    assert run("--prepare", "--workers", 1) == 0
    assert "3 entries (3 written)" in capsys.readouterr().out
    assert kinds(tmp_path / "named" / "cache") == ["matrix", "mx", "variants"]
    assert settings() == (None, False, False)
    # A cache that would not stand in for the probes is not a prepared one, so the exit is 1.
    target.mx[LABEL] = mx_cases("error")
    target.keys["source"] = "another tree"
    fresh(monkeypatch)
    assert run("--coverage-cache", target.cache, "--prepare", "--workers", 1) == 1
    said = capsys.readouterr()
    assert f"NOT PREPARED: {ARCH} in {target.cache}: 3 entries (2 written, 1 failed)" in said.out
    assert "stops at what it does not hold" in said.err
    # The types and the forms are probed on the CPUs the command may use. The MX cases get
    # the count a build would give them. That is --workers where it is given, else the
    # smaller of that and the build's default (``coverage.prepare``).
    asked = []

    def prepare(arch, workers=1, progress=None, mx_workers=None):
        asked.append((workers, mx_workers))
        return {"arch": arch, "directory": str(target.cache), "entries": [], "complete": True}

    monkeypatch.setattr(coverage, "prepare", prepare)
    fakes.machine(monkeypatch)
    assert run("--coverage-cache", target.cache, "--prepare") == 0
    assert run("--coverage-cache", target.cache, "--prepare", "--workers", 4) == 0
    assert asked == [(8, None), (4, 4)]


def test_the_cache_options_are_refused_where_they_cannot_hold(
    target, tmp_path, monkeypatch, capsys
):
    def refused(*arguments):
        before = settings()
        with pytest.raises(SystemExit) as usage:
            run(*arguments)
        assert usage.value.code == 2 and settings() == before  # no command leaves its cache
        return capsys.readouterr().err

    job = tmp_path / "jobs" / "job"
    assert "the following arguments are required: --out" in refused()
    assert "it takes --arch, --coverage-cache and --workers, not --out, --type" in refused(
        "--prepare", "--coverage-cache", target.cache, "--out", job, "--type", LABEL
    )
    assert "not --read-only-cache" in refused(
        "--prepare", "--coverage-cache", target.cache, "--read-only-cache"
    )
    assert f"--prepare needs --coverage-cache or {coverage.CACHE_ENV}" in refused("--prepare")
    assert "--read-only-cache needs --coverage-cache" in refused("--out", job, "--read-only-cache")
    assert "is no directory, so nothing was prepared there" in refused(
        "--out", job, "--coverage-cache", target.cache, "--read-only-cache"
    )
    assert "the worker limit must be a positive integer" in refused(
        "--prepare", "--coverage-cache", target.cache, "--workers", -2
    )
    # With a job and a cache inside one another, the job would be written into the cache, or
    # the cache would be part of the job.
    for out, cache in ((target.cache / "job", target.cache), (job, job / "cache")):
        assert "lie inside one another" in refused("--out", out, "--coverage-cache", cache)
    # A directory beside the job is an earlier job to the build's guard, so every read of it
    # would be refused. The command says so before it makes anything.
    beside = tmp_path / "jobs" / "cache"
    beside.mkdir(parents=True)
    said = refused("--out", job, "--coverage-cache", beside)
    assert f"--coverage-cache {beside}: the file-read guard of this command refuses" in said
    assert f"inside the denied library root {beside}" in said
    # A directory the guard denies as it is written, wherever its link leads.
    logic, elsewhere = tmp_path / "logic", tmp_path / "elsewhere"
    logic.mkdir()
    elsewhere.mkdir()
    (logic / "link").symlink_to(elsewhere)
    monkeypatch.setenv("KINTSUGI_LOGIC_ROOT", str(logic))
    for command in (["--out", job], ["--prepare"]):
        said = refused(*command, "--coverage-cache", logic / "link")
        assert f"--coverage-cache {logic / 'link'}: the file-read guard" in said
        assert f"inside the denied library root {logic}" in said
    (logic / "sub").mkdir()
    (tmp_path / "way").symlink_to(logic / "sub")
    said = refused("--out", job, "--coverage-cache", tmp_path / "way" / ".." / "cache")
    assert f"inside the denied library root {logic}" in said  # it leads to logic/cache
    monkeypatch.delenv("KINTSUGI_LOGIC_ROOT")
    # The cache the environment names is held to the same rule once it is to be read only.
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(beside))
    said = refused("--out", job, "--read-only-cache")
    assert f"{coverage.CACHE_ENV} {beside}: the file-read guard" in said
    monkeypatch.delenv(coverage.CACHE_ENV)
    assert not job.exists() and not target.cache.exists() and not list(beside.iterdir())
    assert not list(elsewhere.iterdir())
    # The job directory is judged where its path leads, with a cache option as without one.
    # Written through a directory that is not there, an earlier job's does not pass for new.
    old = tmp_path / "jobs" / "old"
    old.mkdir()
    (old / "scope.json").write_text("{}")
    written = tmp_path / "jobs" / "missing" / ".." / "old"
    assert not written.exists()
    said = refused("--out", written, "--coverage-cache", target.cache)
    assert f"leads to {old}, which exists and is not an empty directory" in said
    # No cache lies inside what its key is computed from (the package, the generator, the
    # rocisa module), because its entries would change the key they are kept under.
    hashed, scanned = tmp_path / "generator", shares._scanned
    monkeypatch.setattr(shares, "_scanned", lambda: [hashed])
    for command in (["--out", job], ["--prepare"]):
        said = refused(*command, "--coverage-cache", hashed / "Kintsugi" / "cache")
        assert f"lies inside {hashed}, which the cache key is computed from" in said
    monkeypatch.setattr(shares, "_scanned", scanned)
    assert not hashed.exists()
    # A cache that is only read must be one, and a temporary directory inside it would take
    # the build's temporary files. That holds for every place ``tempfile`` may choose. Those
    # are what the process has set, the variables, the directories it falls back to and,
    # last, the working directory.
    target.cache.mkdir(parents=True)
    only_read = f"lies inside the cache of --read-only-cache ({target.cache}), which is only read"
    monkeypatch.setenv("TMPDIR", str(target.cache / "scratch"))
    said = refused("--out", job, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"TMPDIR ({target.cache / 'scratch'}) {only_read}" in said
    monkeypatch.delenv("TMPDIR")
    chosen = tempfile.tempdir
    monkeypatch.setattr(tempfile, "tempdir", str(target.cache))
    said = refused("--out", job, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"the temporary directory of this process ({target.cache}) {only_read}" in said
    monkeypatch.setattr(tempfile, "tempdir", chosen)
    assert [name for name, _ in driver._scratch()][-4:] == [
        *(f"the temporary directory {name}" for name in ("/tmp", "/var/tmp", "/usr/tmp")),
        "the working directory",
    ]
    (target.cache / "work").mkdir()
    monkeypatch.chdir(target.cache / "work")
    said = refused("--out", job, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"the working directory ({target.cache / 'work'}) {only_read}" in said
    monkeypatch.chdir(tmp_path)
    (target.cache / "work").rmdir()
    # And it must hold the entries of this toolchain and these sources. The command names
    # what it lacks, probes nothing and makes nothing.
    said = refused("--out", job, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"{target.cache} lacks the problem-type matrix, the form rows of {ARCH}" in said
    assert "prepare the cache again here (--prepare), then build" in said
    # What the command reads while it computes the key for that check, it reads under the
    # rules of its session. A read they refuse stops it, however the reader took the refusal.
    earlier = tmp_path / "jobs" / "earlier" / "library.yaml"  # beside the job, so an earlier job's
    earlier.parent.mkdir()
    earlier.write_text("Solutions: []\n")
    plain = coverage.scorer_digest

    def scorer(arch):
        try:
            open(earlier).close()
        except PermissionError:  # as a scan that goes on without what it may not read
            pass
        return plain(arch)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    said = refused("--out", job, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"refused a read while the cache key was computed ({earlier})" in said
    monkeypatch.setattr(coverage, "scorer_digest", plain)
    # No command writes into a cache that the process has set to be read only. Not as the
    # cache it prepares or keeps its probes in (that directory, one inside it or one around
    # it), not as its job, and not through its temporary files.
    coverage.set_cache_dir(target.cache, read_only=True)
    for command in (
        ["--prepare"],
        ["--prepare", "--coverage-cache", target.cache / "sub"],
        ["--out", job, "--coverage-cache", target.cache],
        ["--out", job, "--coverage-cache", target.cache.parent],
    ):
        assert "the cache that this process only reads" in refused(*command)
    for out in (target.cache / "job", target.cache):
        said = refused("--out", out)
        assert f"the coverage cache {target.cache}, which this process only reads, lie" in said
    monkeypatch.setenv("TMPDIR", str(target.cache / "scratch"))
    said = refused("--out", job)
    assert f"TMPDIR ({target.cache / 'scratch'}) lies inside the coverage cache of this" in said
    monkeypatch.delenv("TMPDIR")
    coverage.set_cache_dir(None)
    # A command that is refused for another reason leaves no cache behind either.
    said = refused("--out", job, "--coverage-cache", target.cache, "--helpers", -1)
    assert "--helpers must not be negative" in said
    assert f"--prepare needs --coverage-cache or {coverage.CACHE_ENV}" in refused("--prepare")
    assert not job.exists() and not list(target.cache.iterdir()) and guard.active() is None
    assert not any(target.calls.values())


def test_a_build_that_names_no_cache_uses_the_environment_s_as_before(
    target, tmp_path, monkeypatch, capsys
):
    """A command that gives no cache option reads and writes the cache the environment names,
    and no rule of the command looks at it."""
    named = tmp_path / "jobs" / "cache"  # beside the job, and not there yet
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(named))
    assert run("--out", tmp_path / "jobs" / "job") == 0
    assert "\nCHECKS PASSED: 4 of 4 libraries" in capsys.readouterr().out
    assert probed(target, 1) and kinds(named) == ["matrix", "variants"]
    assert settings() == (None, False, False)


def job_of(directory):
    """A job that the command line built, as it must agree with another build of the same
    request (``parallel_harness.comparable``), without the audit of its session. That audit
    lists what the process opened, the cache's entries or the probes' files.

    ``parallel_harness`` builds no MX library, so it has no rule for the hashes the freeze
    lists for one. Each is checked against its file here. Those of the record and of the
    audit, which name the job's directory, are then masked, as ``parallel_harness`` masks
    them for a base library. The logic file's stays and is compared, because the fake worker
    writes the same bytes anywhere."""
    found = harness.comparable(json.loads((directory / "zero-shot-job.json").read_text()))
    del found["library-free-audit.json"]
    hashed = {"file": "sha256", "record": "record_sha256", "audit": "audit_sha256"}
    for item in found["freeze.json"]["mx_published"]:
        for name, held in hashed.items():
            assert item[held] == provenance.sha256_file(directory / item[name]), (name, item)
        item["record_sha256"] = item["audit_sha256"] = "<volatile>"
    return found


@needs_generator
def test_a_build_reads_a_prepared_cache_without_probing_or_writing(
    target, tmp_path, monkeypatch, capsys
):
    target.mx[LABEL] = mx_library()
    handed, plain = [], fakes.Pool.worker

    def worker(arch, label, layout, out_dir, deny, options):
        handed.append((label, layout, dict(options)))  # what the library's process is given
        return plain(arch, label, layout, out_dir, deny, options)

    monkeypatch.setattr(fakes.Pool, "worker", worker)
    # A build that probes makes four base libraries and the library of the served MX case.
    assert run("--out", tmp_path / "probing" / "job") == 0
    said = capsys.readouterr().out
    assert "\nCHECKS PASSED: 5 of 5 libraries" in said and probes_said(said) and probed(target, 1)
    planned = list(handed)
    assert [given.get("mx", {}).get("case") for _, _, given in planned].count(
        mx.case_id(SCALED)
    ) == 1
    probing = job_of(tmp_path / "probing" / "job")
    assert len(probing["freeze.json"]["mx_published"]) == 1
    fresh(monkeypatch)
    assert run("--coverage-cache", target.cache, "--prepare", "--workers", 1) == 0
    held = snapshot(target.cache)
    assert probed(target, 2) and probes_said(capsys.readouterr().out)
    # What the command reads while it checks the cache, before its session starts, is read
    # under the session's rules and is in the session's audit. Here that is a file that only
    # that check opens.
    witness, opened, digest = tmp_path / "witness.txt", [], coverage.scorer_digest
    witness.write_text("read once, by the check of the cache\n")

    def scorer(arch):
        if not opened:
            opened.append(witness.read_text())
        return digest(arch)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    for name, options in (("read", ["--read-only-cache"]), ("kept", [])):
        if name == "kept":
            # The first of the two runs in the process that probed and prepared. What that
            # process holds of its own probes is not what it plans from.
            fresh(monkeypatch)
        handed.clear()
        out = tmp_path / name / "job"
        assert run("--out", out, "--coverage-cache", target.cache, *options) == 0
        said = capsys.readouterr().out
        assert "\nCHECKS PASSED: 5 of 5 libraries" in said and not probes_said(said)
        assert probed(target, 2) and snapshot(target.cache) == held, name
        assert settings() == (None, True, False)  # the cache was the command's
        # Every library's process is given what the probing build gave it, the same
        # libraries in the same order and the MX library with the same kernel plan.
        assert handed == planned
        job = json.loads((out / "zero-shot-job.json").read_text())
        produced = job["timing"]["discovery"]
        assert [produced[kind]["computed"] for kind in ("matrix", "variants")] == [False, False]
        session = job["file_read_audit"]["session"]
        assert session["status"] == "guarded" and session["violations"] == 0
        assert str(target.cache) not in session["deny_roots"] + session["allowed_roots"]
        audit = json.loads((out / "library-free-audit.json").read_text())
        assert sorted(p for p in audit["paths"] if p.startswith(str(target.cache))) == sorted(
            str(path) for path in target.cache.iterdir()
        )
        assert (str(witness) in audit["paths"]) is (name == "read") and len(opened) == 1
        # And the job is the probing build's, in its record, every library record and logic
        # file, the scope and the freeze.
        reading = job_of(out)
        assert sorted(reading) == sorted(probing)
        for part in reading:
            assert reading[part] == probing[part], (name, part)
    # Entries of another source tree are not this build's. One that only reads the cache
    # stops before it makes anything. It names what the cache lacks and probes nothing.
    target.keys["source"] = "another tree"
    fresh(monkeypatch)
    out = tmp_path / "other" / "job"
    with pytest.raises(SystemExit) as usage:
        run("--out", out, "--coverage-cache", target.cache, "--read-only-cache")
    said = capsys.readouterr().err
    lacks = f"lacks the problem-type matrix, the form rows, the MX cases of {LABEL} of {ARCH}"
    assert usage.value.code == 2 and lacks in said
    assert probed(target, 2) and snapshot(target.cache) == held and not out.parent.exists()
    # An entry that is there and is not as the prepare step published it stops the build
    # where it is read. Nothing is probed in its place, and no library is built.
    del target.keys["source"]
    with driver._cache(target.cache):
        spoiled = places(target)["variants"][0]
    spoiled.write_text("{not json")
    fresh(monkeypatch)
    handed.clear()
    out = tmp_path / "spoiled" / "job"
    with pytest.raises(coverage.CoverageError, match=f"holds no form rows of {ARCH}"):
        run("--out", out, "--coverage-cache", target.cache, "--read-only-cache")
    assert probed(target, 2) and handed == [] and not list(out.glob("*/*.yaml"))
    assert guard.active() is None and settings() == (None, True, False)
    # The entries a build of this process stored, and the rows it still holds of its probes,
    # are no prepared cache. A command of the same process that only reads that directory
    # finds every file there, and stops where it reads the first.
    own = tmp_path / "own" / "cache"
    fresh(monkeypatch)
    assert run("--out", tmp_path / "writing" / "job", "--coverage-cache", own) == 0
    capsys.readouterr()
    left, probes = snapshot(own), dict(target.calls)
    handed.clear()
    with pytest.raises(coverage.CoverageError, match=f"holds no problem-type matrix of {ARCH}"):
        run("--out", tmp_path / "strict" / "job", "--coverage-cache", own, "--read-only-cache")
    assert target.calls == probes and snapshot(own) == left and handed == []
    assert guard.active() is None and settings() == (None, True, False)


@needs_generator
def test_a_job_planned_from_a_prepared_cache_is_the_job_planned_from_probes(
    target, tmp_path, monkeypatch
):
    target.mx[LABEL] = mx_cases()
    harness.install(monkeypatch, (LABEL,))  # the libraries are stub synthesis in spawned processes
    fresh(monkeypatch)
    probing = harness.build(tmp_path / "probing" / "job", 2)
    assert probed(target, 1) and probing["verdict"]["status"] == "checks_passed"
    assert prepared(target, monkeypatch)["complete"] is True and probed(target, 2)
    held = snapshot(target.cache)
    fresh(monkeypatch)
    coverage.set_cache_dir(target.cache, read_only=True)
    reading = harness.build(tmp_path / "reading" / "job", 2)
    assert probed(target, 2) and snapshot(target.cache) == held
    # The rows a build plans from are those it would have probed, so everything it plans,
    # builds, gates and seals is the same, down to the result, each record and logic file,
    # and the freeze.
    for name in ("served_types", "not_served", "scope", "mx_libraries"):
        assert reading[name] == probing[name], name
    assert harness.comparable(reading) == harness.comparable(probing)
    compared = identity.compare(Path(probing["out_dir"]), Path(reading["out_dir"]))
    assert compared["identical"] is True, compared["differences"]
    assert compared["verdicts"] == ["checks_passed", "checks_passed"]


# --- a job built as shares --------------------------------------------------------------------


@needs_generator
def test_the_shares_of_a_job_and_their_merge_read_a_prepared_cache_or_none(
    target, tmp_path, monkeypatch, capsys
):
    """A share and a merge use no coverage cache (``tests/test_shares_merge.py``) except a
    prepared cache that the process only reads. Each of them then plans from the rows one
    prepare step probed, or stops, and the job is the one a single host builds."""
    target.mx[LABEL] = mx_cases()
    harness.install(monkeypatch, (LABEL,))  # the libraries are stub synthesis in spawned processes
    monkeypatch.setattr(driver, "_worker", merging._worker)
    merging._host(monkeypatch)  # every share and the merge on a host that states the same
    fresh(monkeypatch)
    single = harness.build(tmp_path / "single" / "job", 2)
    assert probed(target, 1) and single["verdict"]["status"] == "checks_passed"
    assert prepared(target, monkeypatch)["complete"] is True and probed(target, 2)
    held = snapshot(target.cache)
    coverage.set_cache_dir(target.cache, read_only=True)
    monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "named"))  # for the processes it starts
    job, said, during = tmp_path / "merged" / "job", [], set()

    def progress(note):
        said.append(note)
        during.add(
            (coverage._cache_dir(), coverage.CACHE_READ_ONLY, os.environ.get(coverage.CACHE_ENV))
        )

    for share in (1, 2):  # each on its own host, a process that has probed nothing
        fresh(monkeypatch)
        part = shares.Share(job, share, 2)
        part.reserve()
        driver.build_all(ARCH, job, workers=2, progress=progress, shares=part)
        part.finish(merging._session(part))
        assert (part.prepared, part.uncached, part.building) == (str(target.cache), None, False)
    fresh(monkeypatch)
    merge = shares.Merge(job, 2)
    result = driver.build_all(
        ARCH,
        job,
        workers=2,
        progress=progress,
        attestation=lambda: dict(merging.GUARDED),
        shares=merge,
    )
    assert (merge.prepared, merge.uncached, merge.building) == (str(target.cache), None, False)
    # Nothing was probed, and the cache is as the prepare step left it. While each of them
    # was built the process read that cache, and the processes it started were given none.
    assert probed(target, 2) and snapshot(target.cache) == held
    assert during == {(target.cache, True, None)}
    assert settings() == (target.cache, True, True)
    assert os.environ[coverage.CACHE_ENV] == str(tmp_path / "named")
    assert len([note for note in said if "read the prepared coverage cache" in note]) == 3
    assert not [note for note in said if "do not use the coverage cache" in note]
    assert merging._comparable(result) == merging._comparable(single)
    assert result["verdict"] == single["verdict"] and freeze.verify(job)["status"] == "verified"
    # A cache that holds no entry for this process stops a share. Nothing is probed in its
    # place, and the attempt has no outcome for a merge to take.
    target.keys["source"] = "another tree"
    fresh(monkeypatch)
    other = shares.Share(tmp_path / "other" / "job", 1, 1)
    other.reserve()
    with pytest.raises(coverage.CoverageError, match=f"holds no problem-type matrix of {ARCH}"):
        driver.build_all(ARCH, other.job, workers=2, progress=progress, shares=other)
    assert probed(target, 2) and not (other.root / shares.OUTCOME).exists()
    assert settings() == (target.cache, True, True) and not other.building
    del target.keys["source"]
    # The cache a share reads is the prepared one from its first step to its last, because
    # its settings are pinned while it is built. A call that would set another directory, or
    # the same one to be written, is refused where it is made, and so is the end of a
    # ``with`` that began before the build and would put other settings back. Nothing is taken.
    outer = coverage.cache_settings()
    coverage.set_cache_dir(None)
    outer.__enter__()
    coverage.set_cache_dir(target.cache, read_only=True)
    for number, change in enumerate(
        (
            lambda: coverage.set_cache_dir(tmp_path / "another"),
            lambda: coverage.set_cache_dir(target.cache),
            lambda: outer.__exit__(None, None, None),
        )
    ):
        fresh(monkeypatch)
        late = shares.Share(tmp_path / f"late-{number}" / "job", 1, 1)
        late.reserve()

        def changes(note, change=change):
            if " libraries " in note:  # the plan is made, so the rows were read
                change()

        with pytest.raises(coverage.CoverageError, match="may not change now: a share or a"):
            driver.build_all(ARCH, late.job, workers=2, progress=changes, shares=late)
        assert not (late.root / shares.OUTCOME).exists() and not late.building
        assert settings() == (target.cache, True, True)
    # Settings that were changed past that, without the call, are found where the share next
    # looks, and it takes nothing then either.
    fresh(monkeypatch)
    late = shares.Share(tmp_path / "late-3" / "job", 1, 1)
    late.reserve()

    def bypasses(note):
        if " libraries " in note:
            monkeypatch.setattr(coverage, "CACHE_READ_ONLY", False)

    with pytest.raises(shares.ShareError, match="the coverage cache was changed"):
        driver.build_all(ARCH, late.job, workers=2, progress=bypasses, shares=late)
    assert not (late.root / shares.OUTCOME).exists() and not late.building
    assert settings() == (target.cache, True, True)
    assert probed(target, 2) and snapshot(target.cache) == held
    assert not (tmp_path / "another").exists()
    # A cache that the process may write is no prepared one. It is switched off while a share
    # is built, and the share probes for itself.
    coverage.set_cache_dir(target.cache)
    fresh(monkeypatch)
    plain, notes = shares.Share(tmp_path / "plain" / "job", 1, 1), []
    plain.reserve()
    driver.build_all(ARCH, plain.job, workers=2, progress=notes.append, shares=plain)
    assert (plain.prepared, plain.uncached) == (None, str(target.cache)) and probed(target, 3)
    assert any("do not use the coverage cache" in note for note in notes)
    assert snapshot(target.cache) == held and settings() == (target.cache, True, False)
    # The command line gives a share and a merge a prepared cache with --read-only-cache. A
    # cache they would write is refused before anything is made.
    coverage.set_cache_dir(None)
    out = tmp_path / "command" / "job"
    command = ["--arch", ARCH, "--out", str(out), "--coverage-cache", str(target.cache)]
    command += ["--helpers", "0"]  # the stub generator of these libraries takes no helpers
    for part in (["--share", "1/1"], ["--merge-shares", "1"]):
        with pytest.raises(SystemExit) as usage:
            driver.main([*command, *part])
        assert usage.value.code == 2
        assert "read a prepared coverage cache or none" in capsys.readouterr().err
    assert not out.parent.exists()
    for part in (["--share", "1/1"], ["--merge-shares", "1"]):
        fresh(monkeypatch)
        assert driver.main([*command, "--read-only-cache", "--workers", "2", *part]) == 0
        assert "read the prepared coverage cache" in capsys.readouterr().out
    assert freeze.verify(out)["status"] == "verified"
    assert probed(target, 3) and snapshot(target.cache) == held
    assert settings() == (None, True, False) and guard.active() is None
