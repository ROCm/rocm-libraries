# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What a prepared coverage cache holds to when something moves under it. That can be a second
thread of the process, a caller's callback in the middle of a step, a file that is replaced
between two looks, or a directory named in an unusual way.

Each test is one such sequence. The target, its counted probes and the helpers are those of
``test_prepared_cache``. CPU only.
"""

import functools
import json
import os
import threading
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, guard, mx, shares

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_coverage_cache import REAL_GENERATOR_DIGEST
from .test_mx_command import verdict
from .test_prepared_cache import (  # noqa: F401 - target is the fixture
    ARCH,
    FAILED,
    LABEL,
    PROBES,
    STAGE,
    TABLE,
    edited,
    fresh,
    kinds,
    mx_cases,
    mx_library,
    places,
    prepared,
    probed,
    run,
    settings,
    snapshot,
    states,
    target,
)

FORMS = f"checking the problem-type variants of every supported data type on {ARCH}"
GAP = {"status": "gap", "served": False, "reason": "no kernel"}
OTHER = "another-architecture"


def refused(capsys, *arguments):
    """What a command says that is refused before it makes anything. The process has the
    cache settings it had."""
    before = settings()
    with pytest.raises(SystemExit) as usage:
        run(*arguments)
    assert usage.value.code == 2 and settings() == before
    return capsys.readouterr().err


def elsewhere_held():
    """Whether another thread finds the lock of the cache settings taken at this moment."""
    found = []

    def other():
        got = coverage._CACHE_LOCK.acquire(blocking=False)
        found.append(not got)
        if got:
            coverage._CACHE_LOCK.release()

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    return found[0]


class Hold:
    """The lock of the cache settings, noting in ``events`` each time a thread takes it with
    no hold of its own open (``("taken", directory, read only, preparing thread)``, as the
    settings are at that moment) and each time it lets its last hold go (``("let go",)``).
    What a test adds between the two happened inside one hold of the lock."""

    def __init__(self):
        self.lock, self.open, self.events = coverage._CACHE_LOCK, threading.local(), []

    def state(self, name):
        return name, coverage._cache_dir(), coverage.CACHE_READ_ONLY, coverage._PREPARER

    def acquire(self, *arguments, **options):
        got = self.lock.acquire(*arguments, **options)
        if got:
            depth = getattr(self.open, "depth", 0)
            if not depth:
                self.events.append(self.state("taken"))
            self.open.depth = depth + 1
        return got

    def release(self):
        self.open.depth -= 1
        if not self.open.depth:
            self.events.append(("let go",))
        self.lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *error):
        self.release()

    def around(self, name, number=0):
        """The event ``name`` that a test noted (its ``number``-th) and the taking of the hold
        it was noted in, as ``(taken, noted)``. Fails if it was noted in no hold."""
        at = [index for index, event in enumerate(self.events) if event[0] == name][number]
        before = [event[0] for event in self.events[:at]]
        taken = len(before) - 1 - before[::-1].index("taken")
        assert "let go" not in before[taken:], f"{name} was noted while the lock was free"
        return self.events[taken], self.events[at]


# --- the prepare step -------------------------------------------------------------------------


def test_the_forms_of_a_step_are_probed_from_its_one_record_of_the_matrix(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """While the forms are probed another caller changes what the key is computed from and
    takes a served layout out of the matrix the process holds, and puts both back before
    the step looks. The step finds its matrix record by no key it computes again. The forms
    are probed from that record, every layout of it, and name it."""
    borrowed, probe_forms = {}, coverage.variants

    def borrows(said):
        if said == FORMS:
            target.keys["scorer"] = "another device profile"
            borrowed["TT"] = coverage.matrix(ARCH)[0]["layouts"].pop("TT")

    def returning(arch, rows, workers=1, progress=None):
        found = probe_forms(arch, rows, workers, progress)
        if borrowed:  # as they were, once the forms are probed
            coverage.matrix(arch)[0]["layouts"]["TT"] = borrowed.pop("TT")
            del target.keys["scorer"]
        return found

    monkeypatch.setattr(coverage, "variants", returning)
    report = prepared(target, monkeypatch, progress=borrows)
    assert report["complete"] is True and not borrowed and "scorer" not in target.keys
    spots = places(target)
    matrix, forms = (json.loads(spots[name][0].read_text()) for name in ("matrix", "variants"))
    assert sorted(forms["rows"][0]["layouts"]) == sorted(fakes.LAYOUTS)
    assert forms["matrix"] == matrix["prepared"]


def test_form_rows_of_a_matrix_that_is_not_the_step_s_are_not_published(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """Another caller's matrix rows reach the process's memory right after the step has
    dropped what the process kept. The step holds no record of them, so it publishes neither
    them nor form rows that were probed from them."""
    rows, plain, given = coverage.matrix(ARCH), coverage.scorer_digest, []

    def scorer(arch):
        if not given and coverage._pending() is not None:  # the step computes its key
            given.append(coverage._MATRIX.setdefault(ARCH, rows))
        return plain(arch)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    coverage.set_cache_dir(target.cache)
    report = coverage.prepare(ARCH)
    assert given == [rows] and report["complete"] is False
    assert states(report) == {"matrix": "missing", "variants": "missing"}
    assert not target.cache.exists()
    assert target.calls == {"types": PROBES["types"], "forms": 1, "mx": 0}  # the forms once


@needs_generator
def test_a_step_looks_for_tool_failures_in_its_own_records(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """The matrix was probed with a tool failure. Once the step has compared the matrix the
    process holds with its record, and while it compares the MX rows, another caller
    rewrites the failed verdict in the process's memory. The record still holds the failure,
    so neither it nor the form rows probed from it are published."""
    target.mx[LABEL] = mx_cases()
    target.verdicts["TT"] = FAILED
    ended, again, digest = [], coverage._places, mx._digest

    def once_more(arch, labels, fresh=False):
        ended.append(arch)  # the probes have ended
        return again(arch, labels, fresh)

    def rewriting(rows, refused):
        if ended:
            for answer in coverage._MATRIX[ARCH][0]["layouts"].values():
                if answer["status"] == "error":
                    answer["status"] = "gap"
        return digest(rows, refused)

    monkeypatch.setattr(coverage, "_places", once_more)
    monkeypatch.setattr(mx, "_digest", rewriting)
    report = prepared(target, monkeypatch)
    assert ended == [ARCH] and report["complete"] is False
    assert states(report) == {"matrix": "failed", "variants": "failed", f"mx {LABEL}": "written"}
    assert kinds(target.cache) == ["mx"]


@needs_generator
def test_a_step_computes_the_generator_s_fingerprint_from_its_files_again(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """TensileLite keeps the fingerprint of its sources for the process too. A source file
    that is added while the step probes changes the key it compares after its last probe."""
    catalog = pytest.importorskip("tensilelite.Kintsugi.space.catalog")
    tree = ["the generator"]

    @functools.cache
    def fingerprint():
        return tree[0]

    def edits(said):
        if said == FORMS:
            tree[0] = "the generator, with one more file"

    monkeypatch.setattr(catalog, "generator_fingerprint", fingerprint)
    monkeypatch.setattr(coverage, "generator_digest", REAL_GENERATOR_DIGEST)  # asks the catalog
    REAL_GENERATOR_DIGEST.cache_clear()
    try:
        assert coverage._cache_key(ARCH) is not None
        with pytest.raises(coverage.CoverageError, match="cache key .* changed while it was"):
            prepared(target, monkeypatch, progress=edits)
        assert tree == ["the generator, with one more file"] and not target.cache.exists()
    finally:
        REAL_GENERATOR_DIGEST.cache_clear()  # no later test finds the stand-in's digest


def test_a_step_starts_from_no_answer_the_process_kept(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """What the stages of an MX case and the toolchain answered before the step is dropped
    for its architecture, and the toolchain is asked again each time the key is computed,
    which is at the start, after the last probe and after the entries are published."""
    asked = []

    @functools.lru_cache(maxsize=None)
    def caps(arch):
        asked.append("capabilities")
        return {"HasX": True}

    @functools.lru_cache(maxsize=None)
    def encodings(arch):
        asked.append("fp8")
        return frozenset({"OCP"})

    monkeypatch.setattr(coverage, "asm_caps", caps)
    monkeypatch.setattr(coverage, "fp8_encodings", encodings)
    assert coverage._cache_key(ARCH) == coverage._cache_key(ARCH) and len(asked) == 2
    stale = ((mx._LIVE, "a case"), (mx._SCALED, "S"), (mx._LIBRARY, "NN"))
    for table, name in stale:
        for arch in (ARCH, OTHER):
            monkeypatch.setitem(table, (arch, name, 32), {"status": "blocked"})
    monkeypatch.setitem(mx._LIBRARY, STAGE, {"generation": {"status": "blocked"}})
    coverage.set_cache_dir(target.cache)
    report = coverage.prepare(ARCH)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    assert asked == ["capabilities", "fp8"] * 4
    for table, name in stale:
        assert [key[0] for key in table] == [OTHER], name  # another architecture's stays
    assert STAGE not in mx._LIBRARY


@needs_generator
def test_a_step_publishes_in_one_hold_of_the_settings_lock(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """From its checks to its last entry the step holds the lock the settings are assigned
    under, so a caller that would change them gets its turn when every entry is written. The
    step takes the lock, writes the matrix, the form rows and the MX records, and lets go."""
    target.mx[LABEL] = mx_cases()
    hold, order, callers, publish = Hold(), [], [], coverage._publish

    def other():
        with coverage._CACHE_LOCK:
            order.append("another caller")

    def publishing(path, data):
        if not callers:
            callers.append(threading.Thread(target=other))
            callers[0].start()
        callers[0].join(0.2)  # its chance, between two entries too
        order.append(path.name.partition("-")[0])
        hold.events.append((order[-1],))
        return publish(path, data)

    monkeypatch.setattr(coverage, "_CACHE_LOCK", hold)
    monkeypatch.setattr(coverage, "_publish", publishing)
    report = prepared(target, monkeypatch)
    callers[0].join(60)
    assert report["complete"] is True
    assert order == ["matrix", "variants", "mx", "another caller"]
    names = [event[0] for event in hold.events]
    first = names.index("matrix")
    assert names[first - 1 : first + 4] == ["taken", "matrix", "variants", "mx", "let go"]
    assert names.count("matrix") == 1


def test_form_rows_are_not_published_beside_a_matrix_that_was_not_written(
    target, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    """The cache is the one the environment names. While the matrix is written the variable
    names another directory, and the cache again before the form rows are. The matrix is not
    written, and the form rows are not published without it."""
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(target.cache))
    publish = coverage._publish

    def renamed(path, data):
        if not path.name.startswith("matrix-"):
            return publish(path, data)
        monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "elsewhere"))
        try:
            return publish(path, data)
        finally:
            monkeypatch.setenv(coverage.CACHE_ENV, str(target.cache))

    monkeypatch.setattr(coverage, "_publish", renamed)
    report = coverage.prepare(ARCH)
    assert report["complete"] is False
    assert states(report) == {"matrix": "missing", "variants": "missing"}
    assert not list(target.cache.glob("*.json")) and not (tmp_path / "elsewhere").exists()


def test_a_step_is_not_run_with_a_compiler_launcher(
    target, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """The cache key holds what the assembler answers, not a program that runs in front of
    it. No share is built with a launcher, so no cache is prepared with one either."""
    coverage.set_cache_dir(target.cache)
    for name in shares.LAUNCHERS:
        monkeypatch.setenv(name, "a-launcher")
        with pytest.raises(coverage.CoverageError, match=f"{name} is set: the cache is"):
            coverage.prepare(ARCH)
        assert run("--coverage-cache", target.cache, "--prepare", "--workers", 1) == 1
        assert f"NOT PREPARED: {name} is set" in capsys.readouterr().err
        monkeypatch.delenv(name)
    assert not target.cache.exists() and not any(target.calls.values())
    # Nothing was spent, so without the launcher the same process prepares the cache.
    assert coverage.prepare(ARCH)["complete"] is True and probed(target, 1)


def test_another_architecture_is_answered_from_memory_while_a_step_runs(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """A thread that asks for another architecture during a step gets the rows the process
    holds of it, as outside a step. Nothing of them reaches the cache."""
    rows, seen = coverage.matrix(OTHER), []
    probes = dict(target.calls)

    def asks(said):
        if not seen:
            thread = threading.Thread(target=lambda: seen.append(coverage.matrix(OTHER)))
            thread.start()
            thread.join(60)  # the step waits for the answer, which is in memory
            assert not thread.is_alive()

    coverage.set_cache_dir(target.cache)
    report = coverage.prepare(ARCH, progress=asks)
    assert report["complete"] is True and len(seen) == 1 and seen[0] is rows
    assert target.calls == {name: count + PROBES.get(name, 0) for name, count in probes.items()}
    assert kinds(target.cache) == ["matrix", "variants"]
    assert all(ARCH in path.name and OTHER not in path.name for path in target.cache.iterdir())


@needs_generator
def test_a_build_s_store_does_not_take_the_place_of_a_prepared_entry(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """A second thread misses a type's MX record while a step runs and is held before its
    probe. The step publishes the record and ends; the thread probes and stores. The cache
    may be written again by then, but the record a prepare step published stays, because a
    build's own in its place would stop every process that only reads the cache."""
    target.mx[LABEL] = mx_cases()
    paused, resume, found = threading.Event(), threading.Event(), []

    def waits(said):
        paused.set()
        assert resume.wait(60)  # until the step has ended

    def asks():
        try:
            found.append(mx.matrix(ARCH, only=[LABEL], progress=waits))
        finally:
            paused.set()  # also if it never came to its probe, so the step is not left waiting

    other = threading.Thread(target=asks, daemon=True)

    def starts(said):
        if not paused.is_set():
            other.start()
            assert paused.wait(60)  # until the other thread has missed the record and is held

    try:
        report = prepared(target, monkeypatch, progress=starts)
        assert report["complete"] is True and set(states(report).values()) == {"written"}
        held = snapshot(target.cache)
    finally:
        resume.set()  # whatever happened, the other thread is not left waiting either
    other.join(60)
    assert not other.is_alive()
    assert found == [{LABEL: target.mx[LABEL]}] and target.calls["mx"] == 2  # it probed itself
    assert coverage.cache_writable() and snapshot(target.cache) == held
    # The same for a probe process that is handed the directory, and for a build that
    # stores the types and the forms it probed meanwhile.
    fresh(monkeypatch)
    assert mx._pooled(ARCH, LABEL, target.cache, None) == (target.mx[LABEL], None)
    assert target.calls["mx"] == 3 and snapshot(target.cache) == held
    for kind in ("matrix", "variants"):
        path, key = places(target)[kind]
        rows = coverage._cache_load(path, kind, key)
        assert rows is not None
        coverage._cache_store(path, kind, key, rows)
    assert snapshot(target.cache) == held
    # Where no prepare step's entry lies, a build stores its own.
    path.unlink()
    coverage._cache_store(path, kind, key, rows)
    assert "prepared" not in json.loads(path.read_text())
    assert coverage._cache_load(path, kind, key) == rows


@needs_generator
def test_an_mx_record_is_written_and_cleaned_up_under_the_settings_lock(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """A record is written, and what a write that failed left is removed, inside one hold of
    the lock the settings are assigned under, so no thread makes the cache read only, or
    starts to prepare it, in between."""
    target.mx[LABEL] = mx_cases()
    coverage.set_cache_dir(target.cache)
    held = []

    def watched(step, function):
        def call(*arguments, **options):
            held.append((step, elsewhere_held()))
            return function(*arguments, **options)

        return call

    class Watched:
        """The ``os`` module as ``mx`` uses it, with the two calls watched."""

        replace = staticmethod(watched("replace", os.replace))
        unlink = staticmethod(watched("unlink", os.unlink))

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(mx, "os", Watched())
    mx._store(ARCH, LABEL, *target.mx[LABEL])
    path = places(target)[f"mx {LABEL}"][0]
    assert held == [("replace", True)] and path.is_file()
    # With a directory where the record goes, the write fails and leaves no file behind.
    path.unlink()
    path.mkdir()
    mx._store(ARCH, LABEL, *target.mx[LABEL])
    assert held[1:] == [("replace", True), ("unlink", True)]
    assert [entry.name for entry in target.cache.iterdir()] == [path.name] and path.is_dir()


# --- a process that only reads the cache ------------------------------------------------------


@needs_generator
def test_a_reader_computes_its_key_once_for_what_it_holds_and_what_it_reads(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """The cache holds the entries of two source trees. While a reader looks, the tree is
    the other one for a moment (a file replaced and put back). The key is computed once per
    call, so the rows are read with the key they are held under, never another tree's rows
    under this tree's name."""
    target.mx[LABEL] = mx_cases()
    assert prepared(target, monkeypatch)["complete"] is True
    target.keys["source"] = "another tree"
    target.verdicts["TT"] = GAP
    target.mx[LABEL] = mx_library()
    assert prepared(target, monkeypatch)["complete"] is True
    del target.keys["source"]
    target.verdicts.clear()
    held, asked = snapshot(target.cache), []

    def source():
        asked.append(len(asked))
        return "another tree" if len(asked) == 2 else "source"

    monkeypatch.setattr(coverage, "source_digest", source)
    coverage.set_cache_dir(target.cache, read_only=True)
    for read, mine in (
        (coverage.matrix, lambda rows: rows[0]["layouts"]["TT"]["status"] == "served"),
        (coverage.variant_rows, lambda rows: "TT" in rows[0]["layouts"]),
        (mx.matrix, lambda cases: cases == {LABEL: mx_cases()}),
    ):
        fresh(monkeypatch)
        asked.clear()
        assert mine(read(ARCH)), read.__name__
        assert len(asked) == 1, read.__name__
    assert probed(target, 2) and snapshot(target.cache) == held


def test_a_reader_binds_its_form_rows_under_the_settings_it_began_with(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """The cache holds the form rows and not their matrix. While a reader computes its key,
    another caller sets the same directory to be written. The reader began under settings
    that only read, so it looks for the matrix of its form rows under those, and stops. It
    probes no matrix and writes none."""
    assert prepared(target, monkeypatch)["complete"] is True
    places(target)["matrix"][0].unlink()
    held, probes, plain, switched = snapshot(target.cache), dict(target.calls), None, []

    def source():
        if not switched:
            switched.append(True)
            coverage.set_cache_dir(target.cache)
        return plain()

    plain = coverage.source_digest
    monkeypatch.setattr(coverage, "source_digest", source)
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="holds no form rows"):
        coverage.variant_rows(ARCH)
    assert switched and settings() == (target.cache, True, False)
    assert target.calls == probes and snapshot(target.cache) == held


def test_a_read_only_directory_is_the_one_its_words_named_when_it_was_set(
    target, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    """A directory that is only read is resolved when it is set. The rows are held under
    it, so the same relative words, set again where they name another directory, do not get
    the first directory's rows."""
    first, second = tmp_path / "first", tmp_path / "second"
    for place in (first, second):
        place.mkdir()
    target.cache = first / "cache"
    assert prepared(target, monkeypatch)["complete"] is True
    monkeypatch.chdir(first)
    coverage.set_cache_dir("cache", read_only=True)
    fresh(monkeypatch)
    rows = coverage.matrix(ARCH)
    monkeypatch.chdir(second)
    assert coverage.matrix(ARCH) == rows  # still the directory that was set
    coverage.set_cache_dir("cache", read_only=True)  # here one that holds nothing
    with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
        coverage.matrix(ARCH)
    assert coverage._cache_dir() == second / "cache" and not (second / "cache").exists()
    monkeypatch.chdir(first)
    assert coverage._cache_dir() == second / "cache"
    coverage.set_cache_dir("cache", read_only=True)
    assert coverage._cache_dir() == first / "cache" and coverage.matrix(ARCH) == rows
    assert probed(target, 1)


def test_rows_read_from_one_directory_are_not_another_directory_s(
    target, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    """Two prepared caches hold other rows under one key. A reader holds what it read under
    the directory it read it from."""
    first = target.cache
    assert prepared(target, monkeypatch)["complete"] is True
    target.cache = tmp_path / "second" / "cache"
    target.verdicts["TT"] = GAP
    assert prepared(target, monkeypatch)["complete"] is True
    fresh(monkeypatch)
    coverage.set_cache_dir(first, read_only=True)
    served = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    coverage.set_cache_dir(target.cache, read_only=True)
    other = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    assert served[0][0]["layouts"]["TT"]["status"] == "served"
    assert other[0][0]["layouts"]["TT"]["status"] == "gap"
    assert "TT" in served[1][0]["layouts"] and "TT" not in other[1][0]["layouts"]
    coverage.set_cache_dir(first, read_only=True)
    assert (coverage.matrix(ARCH), coverage.variant_rows(ARCH)) == served
    assert probed(target, 2)


@needs_generator
def test_a_reader_without_a_cache_key_stops(target, monkeypatch):  # noqa: F811 - the fixture
    """Without a key (the generator cannot be read) nothing can be looked up, and a process
    that only reads the cache probes nothing in its place."""
    target.mx[LABEL] = mx_cases()
    assert prepared(target, monkeypatch)["complete"] is True
    held = snapshot(target.cache)
    target.keys["generator"] = None
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    for read in (coverage.matrix, coverage.variant_rows, coverage.lacking):
        with pytest.raises(coverage.CoverageError, match=f"no cache key for {ARCH}"):
            read(ARCH)
    for read in (mx.matrix, coverage.mx_matrix):
        with pytest.raises(coverage.CoverageError, match=f"holds no MX cases of {LABEL}"):
            read(ARCH)
    assert probed(target, 1) and snapshot(target.cache) == held


def test_an_entry_that_is_no_text_is_a_miss_and_a_step_replaces_it(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """A regular file whose bytes are no text is an entry that cannot be read. A reader
    stops at it as at any other, and the next prepare step probes and replaces it."""
    assert prepared(target, monkeypatch)["complete"] is True
    path, key = places(target)["matrix"]
    path.write_bytes(b"\xff\xfe{")
    assert coverage._entry(path) is None and coverage._prepared(path, "matrix", key) is None
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match="holds no problem-type matrix"):
        coverage.matrix(ARCH)
    assert path.read_bytes() == b"\xff\xfe{" and probed(target, 1)
    report = prepared(target, monkeypatch)
    assert report["complete"] is True
    assert states(report) == {"matrix": "written", "variants": "kept"}


@needs_generator
def test_an_mx_record_of_another_type_is_not_taken_under_this_type_s_name(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """The key of an MX record is the same for every type. The record of another type, put
    in this type's place with this type's name in its header, keeps valid digests and the
    prepare step's mark. A reader does not take it, because every case of a record must be
    of the type it is read for. The next prepare step probes the type again and replaces the
    record."""
    other = "c"
    monkeypatch.setitem(TABLE, other, dict(TABLE[LABEL]))
    theirs = ([verdict(mx.plain_case(other, "NN"), "excluded", "generation", "no kernel")], {})
    target.mx.update({LABEL: mx_cases(), other: theirs})
    assert prepared(target, monkeypatch)["complete"] is True
    spots = places(target)
    (mine, key), (path, _) = spots[f"mx {LABEL}"], spots[f"mx {other}"]
    published = mine.read_bytes()
    record = json.loads(path.read_text())
    assert record.pop("label") == other
    mine.write_text(json.dumps(dict(record, label=LABEL)))
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    with pytest.raises(coverage.CoverageError, match=f"holds no MX cases of {LABEL} of {ARCH}"):
        mx.matrix(ARCH)
    assert mx._read(mine, key, LABEL, True) is None
    assert mx.matrix(ARCH, only=[other]) == {other: theirs} and target.calls["mx"] == 2
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and states(report)[f"mx {LABEL}"] == "written"
    assert mine.read_bytes() == published and target.calls["mx"] == 3


def test_form_rows_are_taken_only_as_a_full_answer_for_their_matrix(
    target, monkeypatch  # noqa: F811 - the fixture
):
    """A prepared record of form rows is taken only if it holds a verdict for every form the
    probe asks of the matrix it names. An empty list, or one that lacks a layout the matrix
    serves, is well-formed and signed, and a job planned from it would lack libraries. A
    reader stops at it, and a prepare step probes the forms again. A matrix that serves
    nothing asks no form, so its form rows are the empty list."""
    assert prepared(target, monkeypatch)["complete"] is True
    path, key = places(target)["variants"]
    published = path.read_bytes()

    def emptied(record):
        record["rows"] = []

    def shortened(record):
        for part in ("layouts", "reasons"):
            record["rows"][0][part].pop("TT")

    for change in (emptied, shortened):
        edited(path, change, sign=True)
        assert coverage._cache_load(path, "variants", key) is not None  # well-formed rows
        coverage.set_cache_dir(target.cache, read_only=True)
        fresh(monkeypatch)
        with pytest.raises(coverage.CoverageError, match="holds no form rows"):
            coverage.variant_rows(ARCH)
        report = prepared(target, monkeypatch)
        assert states(report) == {"matrix": "kept", "variants": "written"}, change.__name__
        assert path.read_bytes() == published
    assert target.calls == {"types": PROBES["types"], "forms": 3, "mx": 0}
    target.keys["source"] = "a tree that serves nothing"
    for layout in fakes.LAYOUTS:
        target.verdicts[layout] = GAP
    monkeypatch.setattr(coverage, "variants", lambda arch, rows, workers=1, progress=None: [])
    report = prepared(target, monkeypatch)
    assert report["complete"] is True and set(states(report).values()) == {"written"}
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH)[0]["served"] is False and coverage.variant_rows(ARCH) == []


# --- the settings and the driver's command line -----------------------------------------------


def test_the_settings_are_set_and_pinned_in_one_step(
    target, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    """A command that only reads its cache sets it and pins it in one hold of the settings'
    lock, and a prepare step starts and pins in one. A call of another thread that arrives
    in between is answered when the lock is free. The settings are pinned by then, and
    stay so until the command or the step has ended, so the call is refused."""
    hold, elsewhere, mine = Hold(), tmp_path / "elsewhere", threading.get_ident()
    outcomes, callers, pin = [], [], coverage.pinned

    def other():
        try:
            coverage.set_cache_dir(elsewhere)
            outcomes.append("set")
        except coverage.CoverageError as refusal:
            outcomes.append(str(refusal))

    def pins(why):
        hold.events.append(hold.state("pin"))
        callers.append(threading.Thread(target=other))
        callers[-1].start()  # a call that arrives at this point
        return pin(why)

    def served(said=None):
        """While the settings are pinned, the other thread's call has its answer."""
        callers[-1].join(60)
        assert not callers[-1].is_alive()

    monkeypatch.setattr(coverage, "_CACHE_LOCK", hold)
    monkeypatch.setattr(coverage, "pinned", pins)
    target.cache.mkdir(parents=True)
    with driver._cache(target.cache, True):
        served()
        assert coverage._settings() == (target.cache, True)
    # The command took the lock, set its cache and pinned it before it let the lock go.
    taken, pinned = hold.around("pin")
    assert taken[1:3] == (None, False) and pinned[1:3] == (target.cache, True)
    assert len(outcomes) == 1 and "may not change now: this command reads" in outcomes[0]
    assert settings() == (None, True, False)
    coverage.set_cache_dir(target.cache)
    report = coverage.prepare(ARCH, progress=served)
    # The step took the lock, became the thread that prepares and pinned the settings.
    taken, pinned = hold.around("pin", 1)
    assert taken[3] is None and pinned[1:] == (target.cache, False, mine)
    assert report["complete"] is True and report["directory"] == str(target.cache)
    assert len(outcomes) == 2 and "may not change now: a prepare step" in outcomes[1]
    assert not elsewhere.exists() and kinds(target.cache) == ["matrix", "variants"]


def test_a_read_only_cache_of_the_process_is_the_command_s_when_it_names_none(
    target, tmp_path, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """A cache that the process has set to be read only is held to the rules of
    --read-only-cache by a command that names no cache. They say where it may lie, what it
    must hold, and that it stays as it is set while the command runs."""
    job = tmp_path / "jobs" / "job"
    beside = tmp_path / "jobs" / "cache"  # beside the job, so an earlier job to its guard
    beside.mkdir(parents=True)
    coverage.set_cache_dir(beside, read_only=True)
    said = refused(capsys, "--out", job)
    assert f"the cache directory of this process, {beside}: the file-read guard" in said
    target.cache.mkdir(parents=True)
    coverage.set_cache_dir(target.cache, read_only=True)
    said = refused(capsys, "--out", job)
    lacks = f"{target.cache} lacks the problem-type matrix, the form rows of {ARCH}"
    assert f"the read-only cache of this process: {lacks}" in said
    assert not job.exists() and not any(target.calls.values())
    assert prepared(target, monkeypatch)["complete"] is True
    coverage.set_cache_dir(target.cache, read_only=True)
    fresh(monkeypatch)
    held, tried, build = snapshot(target.cache), [], driver.build_all

    def building(*arguments, **options):
        try:
            coverage.set_cache_dir(tmp_path / "another")
            tried.append("set")
        except coverage.CoverageError as refusal:
            tried.append(str(refusal))
        return build(*arguments, **options)

    monkeypatch.setattr(driver, "build_all", building)
    assert run("--out", job) == 0
    assert "\nCHECKS PASSED: 4 of 4 libraries" in capsys.readouterr().out
    assert len(tried) == 1 and "may not change now: this command reads the coverage" in tried[0]
    assert probed(target, 1) and snapshot(target.cache) == held
    assert settings() == (target.cache, True, True) and guard.active() is None


@needs_generator
def test_the_check_before_a_share_s_session_denies_its_earlier_attempts(
    target, tmp_path, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """A share's session may read the attempt it writes and no earlier one. The check of
    the cache before the session reads under the same rule. What it is refused there is a
    usage error, before an attempt is reserved."""
    job = tmp_path / "jobs" / "job"
    part = shares.Share(job, 1, 2)
    earlier = part.reserve()
    record = earlier / "device.json"
    record.write_text("{}\n")
    rules = driver._rules(job, [], shares.Share(job, 1, 2))
    assert f"inside the denied library root {earlier}" == rules.reason(str(record))
    assert rules.reason(str(part.place(1) / ("0" * 16) / "audit.json")) is None  # its own
    assert prepared(target, monkeypatch)["complete"] is True
    coverage.set_cache_dir(None)
    fresh(monkeypatch)
    plain = coverage.scorer_digest

    def scorer(arch):
        try:  # as a reader that goes on without what it may not read
            open(record).close()
        except PermissionError:
            pass
        return plain(arch)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    command = ["--out", job, "--share", "1/2", "--helpers", 0]
    said = refused(capsys, *command, "--coverage-cache", target.cache, "--read-only-cache")
    assert f"refused a read while the cache key was computed ({record})" in said
    assert [path.name for path in part.place(1).iterdir()] == [earlier.name]
    assert probed(target, 1)


@needs_generator
def test_a_read_refused_before_the_session_is_a_usage_error(
    target, tmp_path, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """The key of the MX records holds the digest of the API tables. A guard that denies
    that file refuses its read with an error of its own, and so can the system. Either
    way the command says what was refused and makes nothing."""
    target.mx[LABEL] = mx_cases()
    assert prepared(target, monkeypatch)["complete"] is True
    coverage.set_cache_dir(None)
    fresh(monkeypatch)
    job = tmp_path / "jobs" / "job"
    command = ["--out", job, "--coverage-cache", target.cache, "--read-only-cache"]
    monkeypatch.setenv("KINTSUGI_DENY_PATHS", str(mx.API_FILE))
    said = refused(capsys, *command)
    assert f"refused a read while the cache key was computed ({mx.API_FILE})" in said
    monkeypatch.delenv("KINTSUGI_DENY_PATHS")

    def unreadable(arch):
        raise PermissionError("the device record may not be read")

    monkeypatch.setattr(coverage, "lacking", unreadable)
    assert "--read-only-cache: the device record may not be read" in refused(capsys, *command)
    assert not job.parent.exists() and probed(target, 1) and guard.active() is None


def test_what_the_check_of_a_read_only_cache_read_is_counted_in_the_session_s_audit(
    target, tmp_path, monkeypatch  # noqa: F811 - the fixture
):
    """The accesses the guard checked while the command looked at its cache, before its
    session, are counted in the session's audit with the paths."""
    assert prepared(target, monkeypatch)["complete"] is True
    coverage.set_cache_dir(None)
    fresh(monkeypatch)
    witness, digest = tmp_path / "witness.txt", coverage.scorer_digest
    witness.write_text("read by the check of the cache\n")
    counted, check, build = [], driver._use_cache, driver.build_all

    def scorer(arch):
        if not counted:
            witness.read_text()
        return digest(arch)

    def checking(parser, args, rules, *more):
        cache = check(parser, args, rules, *more)
        counted.append(rules.events)
        return cache

    def building(*arguments, **options):
        counted.append(guard.active().events)  # when the build starts
        return build(*arguments, **options)

    monkeypatch.setattr(coverage, "scorer_digest", scorer)
    monkeypatch.setattr(driver, "_use_cache", checking)
    monkeypatch.setattr(driver, "build_all", building)
    out = tmp_path / "jobs" / "job"
    assert run("--out", out, "--coverage-cache", target.cache, "--read-only-cache") == 0
    assert counted[0] >= 1 and counted[1] >= counted[0]
    audit = json.loads((out / "library-free-audit.json").read_text())
    assert audit["events_checked"] >= counted[1] and str(witness) in audit["paths"]


def test_no_cache_lies_inside_the_shares_of_a_job_and_no_job_inside_a_read_only_cache(
    target, tmp_path, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """The directory beside a job is its shares', whether the job is built as shares or
    not. And nothing is made inside a cache that the process only reads, or around it, by a
    share, a merge or a build that is started through the API."""
    job = tmp_path / "jobs" / "job"
    cache = shares.home(job) / "cache"  # not there yet, so no rule of the guard names it
    said = refused(capsys, "--out", job, "--coverage-cache", cache)
    assert f"--coverage-cache {cache} lies inside the shares of the job" in said
    assert not job.parent.exists() and not any(target.calls.values())
    assert prepared(target, monkeypatch)["complete"] is True
    held, inside = snapshot(target.cache), target.cache / "job"
    late = shares.Share(inside, 1, 1)  # made while the cache may still be written
    coverage.set_cache_dir(target.cache, read_only=True)
    for make in (late.reserve, lambda: shares.Share(inside, 1, 1), lambda: shares.Merge(inside, 1)):
        with pytest.raises(shares.ShareError, match="which this process only reads"):
            make()
    for out in (inside, target.cache, target.cache.parent):
        with pytest.raises(ValueError, match="only reads, lie inside one another"):
            driver.build_all(ARCH, out)
    assert snapshot(target.cache) == held and probed(target, 1)
    assert sorted(path.name for path in target.cache.parent.iterdir()) == ["cache"]


def test_no_temporary_directory_lies_inside_a_cache_that_is_only_read(
    target, tmp_path, monkeypatch, capsys  # noqa: F811 - the fixture
):
    """The probes of --prepare write temporary files too, but not into a cache that the
    process only reads, whatever cache the command prepares. And a temporary directory is
    looked at where ``tempfile`` puts its files, which is not where the system leads when the
    path has a ".." after a link."""
    target.cache.mkdir(parents=True)
    coverage.set_cache_dir(target.cache, read_only=True)
    monkeypatch.setenv("TMPDIR", str(target.cache / "scratch"))
    command = ["--prepare", "--workers", 1, "--coverage-cache", tmp_path / "another" / "cache"]
    said = refused(capsys, *command)
    inside = f"TMPDIR ({target.cache / 'scratch'}) lies inside the coverage cache of this process"
    assert inside in said
    assert not (tmp_path / "another").exists() and not any(target.calls.values())
    coverage.set_cache_dir(None)
    (tmp_path / "x").mkdir()
    (tmp_path / "else" / "dir").mkdir(parents=True)
    (tmp_path / "x" / "link").symlink_to(tmp_path / "else" / "dir")
    cache, written = tmp_path / "x" / "cache", tmp_path / "x" / "link" / ".." / "cache"
    cache.mkdir()
    assert written.resolve() == tmp_path / "else" / "cache"
    assert Path(os.path.abspath(written)) == cache
    monkeypatch.setenv("TMPDIR", str(written))
    command = ["--out", tmp_path / "jobs" / "job", "--coverage-cache", cache, "--read-only-cache"]
    said = refused(capsys, *command)
    assert f"TMPDIR ({cache}) lies inside the cache of --read-only-cache ({cache})" in said
    assert not (tmp_path / "jobs").exists() and not list(cache.iterdir())
