# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of discovery shared between callers and probed in worker processes.

The rows, cache records and job are the same for any worker count. Stub probes run in real
spawned processes, and the last test uses the real generator. CPU only.
"""

import contextlib
import copy
import json
import multiprocessing
import os
import re
import runpy
import threading
import time

import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import attest, axes, coverage, discovery, driver, freeze, guard
from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.mcp import server as server_module

from . import discovery_stubs as stubs
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

ARCH = "gfxX"
REAL_ARCH = "gfx1201"
REAL_REPORT = coverage.report  # the job fakes replace it; one test puts it back
PATIENCE = 60  # seconds a test waits for another thread or process before failing


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """``coverage`` with the stub probes and no cache; returns the stubs' call log."""
    log = tmp_path / "probes.log"
    monkeypatch.setenv(stubs.LOG, str(log))
    monkeypatch.delenv(stubs.OPEN, raising=False)
    monkeypatch.delenv(stubs.OPEN_FOR, raising=False)
    monkeypatch.delenv(stubs.WORKERS, raising=False)
    monkeypatch.setattr(coverage, "candidates", stubs.candidates)
    monkeypatch.setattr(coverage, "layouts", stubs.layouts)
    monkeypatch.setattr(coverage, "probe", stubs.probe)
    monkeypatch.setattr(coverage, "_same_kernel", stubs.same_kernel)
    monkeypatch.setattr(coverage, "variants", stubs.variants)
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "_SCORER", {})
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", True)
    fresh(monkeypatch)
    return log


def fresh(monkeypatch):
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})


def cache_in(directory, monkeypatch):
    """Turn the on-disk cache on, with fixed digests for everything the stubs do not have."""
    monkeypatch.setattr(coverage, "asm_caps", lambda arch: {"HasX": True})
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    for part in ("scorer", "generator", "source"):
        monkeypatch.setattr(coverage, f"{part}_digest", lambda *arch: "digest")
    coverage.set_cache_dir(directory)


def entries(log, ended=False):
    """What the stubs logged as their calls started (or, with ``ended``, as they ended)."""
    found = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [entry for entry in found if bool(entry.get("ended")) is ended]


def most_at_once(log):
    """The most stub calls that were running at the same time."""
    edges = [(e["at"], 1) for e in entries(log)] + [(e["at"], -1) for e in entries(log, True)]
    running = most = 0
    for _, step in sorted(edges):
        running += step
        most = max(most, running)
    return most


def denied_library(tmp_path, monkeypatch, only=None):
    """A logic file under a denied root that the stubs (or only the call ``only``) open."""
    library = tmp_path / "denied" / "Tensile" / "Logic" / "library.yaml"
    library.parent.mkdir(parents=True)
    library.write_text("Solutions: []\n")
    monkeypatch.setenv(stubs.OPEN, str(library))
    if only:
        monkeypatch.setenv(stubs.OPEN_FOR, only)
    return library


def workers_started(tmp_path, monkeypatch):
    """Have every probe process note itself as it starts, before any probe, in a file of its
    own. Returns a function that gives the pids noted so far."""
    noted = tmp_path / "workers.log"
    monkeypatch.setenv(stubs.WORKERS, str(noted))
    monkeypatch.setattr(discovery, "adopt_preflight", stubs.adopted)  # the matrix pool's setup
    return lambda: {int(pid) for pid in noted.read_text().split()} if noted.exists() else set()


def started(log, label, layout):
    """The position of a stub call in the log, which is in start order."""
    return [(e["label"], e["layout"]) for e in entries(log)].index((label, layout))


def until(condition):
    deadline = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def threads(count, target):
    """Run ``target(index)`` on ``count`` threads. Returns ``(threads, results, errors)``."""
    results, errors = [None] * count, [None] * count

    def body(index):
        try:
            results[index] = target(index)
        except BaseException as error:  # noqa: BLE001 - the test inspects it
            errors[index] = error

    found = [threading.Thread(target=body, args=(index,)) for index in range(count)]
    for thread in found:
        thread.start()
    return found, results, errors


def gone(pids):
    """Whether every process of ``pids`` has exited (``budget.ended``). One that only waits
    to be taken out of the process table has, and it stays there on a host where nothing
    collects orphans."""
    return all(budget_module.ended(pid) for pid in pids)


# --- one result for simultaneous callers -----------------------------------------------------


def test_simultaneous_callers_share_one_computation():
    memo, calls, waiting, release = {}, [], [], threading.Event()

    def compute():
        calls.append(1)
        assert release.wait(PATIENCE)
        return ["rows"]

    found, results, errors = threads(
        5, lambda _: discovery.once("matrix", memo, ARCH, compute, waiting.append)
    )
    until(lambda: len(waiting) == 4)
    release.set()
    for thread in found:
        thread.join(PATIENCE)
    assert errors == [None] * 5 and len(calls) == 1
    assert all(result is memo[ARCH] for result in results)
    said = "waiting for another request's support check of gfxX (data types)"
    assert all(m.startswith(said) for m in waiting)
    assert discovery._FLIGHTS == {}
    assert discovery.once("matrix", memo, ARCH, compute) is memo[ARCH] and len(calls) == 1


def test_a_shared_error_answers_every_waiting_caller_and_is_not_kept():
    memo, calls, waiting, release = {}, [], [], threading.Event()

    def compute():
        calls.append(1)
        assert release.wait(PATIENCE)
        raise coverage.CoverageError("no assembler")

    def ask(_):
        return discovery.once("matrix", memo, ARCH, compute, waiting.append, coverage.CoverageError)

    found, _, errors = threads(3, ask)
    until(lambda: len(waiting) == 2)
    release.set()
    for thread in found:
        thread.join(PATIENCE)
    assert len(calls) == 1 and memo == {} and discovery._FLIGHTS == {}
    assert all(type(e) is coverage.CoverageError and str(e) == "no assembler" for e in errors)
    assert len({id(error) for error in errors}) == 3  # each caller raises its own
    with pytest.raises(coverage.CoverageError):
        ask(0)
    assert len(calls) == 2  # a later caller asks again


def test_a_waiting_caller_computes_for_itself_after_another_callers_own_failure():
    memo, calls, waiting, release = {}, [], [], threading.Event()

    def compute():
        calls.append(1)
        if len(calls) == 1:
            assert release.wait(PATIENCE)
            raise Cancelled("the server stopped this job")
        return ["rows"]

    def ask(_):
        return discovery.once("matrix", memo, ARCH, compute, waiting.append, coverage.CoverageError)

    found, results, errors = threads(2, ask)
    until(lambda: len(waiting) == 1)
    release.set()
    for thread in found:
        thread.join(PATIENCE)
    assert sorted(type(error).__name__ for error in errors) == ["Cancelled", "NoneType"]
    assert ["rows"] in results and memo == {ARCH: ["rows"]} and len(calls) == 2


def test_a_cancelled_waiter_stops_waiting_and_the_producer_goes_on(monkeypatch):
    monkeypatch.setattr(discovery, "WAIT_NOTICE_S", 0.02)
    memo, seen, begun, release = {}, [], threading.Event(), threading.Event()

    def compute():
        begun.set()
        assert release.wait(PATIENCE)
        return ["rows"]

    def progress(message):
        seen.append(message)
        if len(seen) == 3:
            raise Cancelled("the server stopped this job")

    found, results, errors = threads(1, lambda _: discovery.once("matrix", memo, ARCH, compute))
    assert begun.wait(PATIENCE)
    with pytest.raises(Cancelled):
        discovery.once("matrix", memo, ARCH, compute, progress)
    release.set()
    found[0].join(PATIENCE)
    assert len(seen) == 3 and results == [["rows"]] and errors == [None]


def test_a_producer_that_asks_again_does_not_wait_for_itself():
    memo = {}

    def compute():
        return discovery.once("matrix", memo, ARCH, lambda: ["inner"]) + ["outer"]

    assert discovery.once("matrix", memo, ARCH, compute) == ["inner", "outer"]
    assert memo == {ARCH: ["inner", "outer"]} and discovery._FLIGHTS == {}


def test_matrix_and_variant_callers_share_one_enumeration(monkeypatch):
    labels = {"a->a/a": {"key": ["A"] * 4}, "b->b/b": {"key": ["B"] * 4}}
    calls, release = {"probe": 0, "variants": 0}, threading.Event()

    def probe(arch, label, layout="NN"):
        calls["probe"] += 1
        assert release.wait(PATIENCE)
        verdict = {"type": label, "layout": layout, "key": labels[label]["key"]}
        return dict(verdict, status="served", served=True, reason="", ranked_by_origami=True)

    def variants(arch, rows):
        calls["variants"] += 1
        return [{"type": row["type"], "variant": "v"} for row in rows]

    monkeypatch.setattr(coverage, "candidates", lambda: labels)
    monkeypatch.setattr(coverage, "layouts", lambda label: ("NN", "NT"))
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "probe", probe)
    monkeypatch.setattr(coverage, "_same_kernel", lambda *arguments: None)
    monkeypatch.setattr(coverage, "variants", variants)
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", True)
    fresh(monkeypatch)
    release.set()
    alone = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    expected = dict(calls)
    assert expected == {"probe": 4, "variants": 1}
    fresh(monkeypatch)
    calls.update(probe=0, variants=0)
    release.clear()
    waiting = []

    def ask(index):
        if index % 2:
            return coverage.variant_rows(ARCH, waiting.append)
        return coverage.matrix(ARCH, waiting.append)

    found, results, errors = threads(6, ask)
    until(
        lambda: sum("support check of gfxX (data types)" in m for m in waiting) >= 2
        and sum("support check of gfxX (problem-type variants)" in m for m in waiting) >= 2
    )
    release.set()
    for thread in found:
        thread.join(PATIENCE)
    assert errors == [None] * 6 and calls == expected
    assert all(rows is coverage._MATRIX[ARCH] for rows in results[::2])
    assert all(rows is coverage._VARIANTS[ARCH] for rows in results[1::2])
    assert (results[0], results[1]) == alone


# --- probes in worker processes --------------------------------------------------------------


@pytest.mark.parametrize("workers", [2, 3, 8])
def test_rows_are_the_serial_rows_for_any_worker_count(stubbed, monkeypatch, workers):
    serial = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    assert {entry["pid"] for entry in entries(stubbed)} == {os.getpid()}
    stubbed.unlink()
    fresh(monkeypatch)
    messages = []
    pooled = (
        coverage.matrix(ARCH, messages.append, workers),
        coverage.variant_rows(ARCH, workers=workers),
    )
    # repr shows that tuples stay tuples and every dictionary keeps its order
    assert pooled == serial and repr(pooled) == repr(serial)
    assert [row["type"] for row in pooled[0]] == list(stubs.LABELS)
    statuses = {row["type"]: row["status"] for row in pooled[0]}
    assert statuses["mixed"] == "gap" and statuses["slow-served"] == "served"
    assert pooled[0][0]["layouts"]["TT"]["reason"] == "probed in TT"  # the full-probe fallback
    log = entries(stubbed)
    assert os.getpid() not in {entry["pid"] for entry in log}
    assert all(entry["guarded"] for entry in log)
    begun = [message for message in messages if message.startswith("checking")]
    said = "checking TensileLite support for {} on " + ARCH
    assert begun == [said.format(label) for label in stubs.LABELS]  # table order
    assert len(messages) == 18 and messages[-1].endswith("(9 of 9)")
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [2, 4])
def test_a_narrow_input_is_probed_per_layout_for_any_worker_count(stubbed, monkeypatch, workers):
    """A type with a 4- or 6-bit input never takes NN's verdict for another layout. Each layout
    gets its own probe (its staged MX verdict), in worker processes as in this one."""
    table = {name: stubs.KEYS[name] for name in ("served", stubs.NARROW)}
    monkeypatch.setattr(coverage, "candidates", lambda: table)
    assert coverage.mx_module().narrow(table[stubs.NARROW]["key"])

    def calls(label):
        return sorted(e["layout"] for e in entries(stubbed) if e["label"] == label)

    found = {}
    for count in (1, workers):
        fresh(monkeypatch)
        stubbed.unlink(missing_ok=True)
        found[count] = coverage.matrix(ARCH, workers=count)
        assert calls(stubs.NARROW) == sorted(stubs.LAYOUTS)  # no same-kernel call
        # a type without one still takes NN's verdict where NN's kernel assembles
        assert calls("served") == ["NN", "NT:same-kernel", "TN:same-kernel", "TT", "TT:same-kernel"]
    assert found[workers] == found[1] and repr(found[workers]) == repr(found[1])
    layouts = found[workers][1]["layouts"]
    assert {layout: v["status"] for layout, v in layouts.items()} == dict(
        NN="served", NT="gap", TN="gap", TT="gap"
    )
    assert layouts["NT"]["reason"] == "probed in NT"


@pytest.mark.parametrize("workers", [2, 4])
def test_a_type_served_outside_nn_has_one_row_for_any_worker_count(stubbed, monkeypatch, workers):
    """A type that is a gap in NN and served in the other layouts gets a probe of its own for
    each of those. The row says how the type is served, from worker processes as from this one."""
    table = {name: stubs.KEYS[name] for name in ("served", stubs.LATE)}
    monkeypatch.setattr(coverage, "candidates", lambda: table)
    found = {}
    for count in (1, workers):
        fresh(monkeypatch)
        stubbed.unlink(missing_ok=True)
        found[count] = coverage.matrix(ARCH, workers=count)
        calls = {e["layout"] for e in entries(stubbed) if e["label"] == stubs.LATE}
        assert calls >= set(stubs.LAYOUTS)  # a full probe of every layout, none takes NN's gap
    assert found[workers] == found[1] and repr(found[workers]) == repr(found[1])
    row = found[workers][1]
    assert {layout: v["status"] for layout, v in row["layouts"].items()} == dict(
        NN="gap", NT="served", TN="served", TT="served"
    )
    assert (row["status"], row["served"]) == ("gap", True)
    # The details of NT, the first served layout, not of NN's gap.
    assert row.get("ranked_by_origami") is True
    assert row.get("kernel_family") == {"family": "mi", "matrix_instruction": [16, 16, 4, 1]}


def test_probes_run_in_several_processes_at_once(tmp_path):
    meeting = tmp_path / "meeting"
    pids = discovery.each(2, stubs.meet, [(str(meeting), 2)] * 2)
    assert len(set(pids)) == 2 and os.getpid() not in pids
    assert discovery.each(4, stubs.square, []) == []
    # results come by position, though the first call finishes last
    assert discovery.each(3, stubs.square, [(3, 0.5), (4, 0.1), (5, 0.0)]) == [9, 16, 25]


def test_a_types_other_layouts_start_when_its_nn_probe_finishes(stubbed):
    coverage.matrix(ARCH, workers=2)
    # "served" answers in NN while the first type is still being probed, so its layouts go
    # next, ahead of the NN probes of the types after it.
    for layout in ("NT:same-kernel", "TN:same-kernel", "TT:same-kernel", "TT"):
        assert started(stubbed, "served", layout) < started(stubbed, "gap", "NN")
        assert started(stubbed, "served", layout) < started(stubbed, "served-3", "NN")
    # a layout-independent verdict is copied, never probed again
    assert [e["layout"] for e in entries(stubbed) if e["label"] == "excluded"] == ["NN"]


def test_the_preflight_scorer_answer_reaches_the_probe_processes(stubbed, monkeypatch):
    def preflight(arch):
        coverage._SCORER[arch] = {"available": False, "detail": "no module"}

    monkeypatch.setattr(coverage, "preflight", preflight)
    serial = coverage.matrix(ARCH)
    fresh(monkeypatch)
    monkeypatch.setattr(coverage, "_SCORER", {})
    pooled = coverage.matrix(ARCH, workers=3)
    assert pooled == serial
    # without the answer a new process would have taken the scorer as available
    assert [row["status"] for row in pooled if row["type"].startswith("served")] == ["gap"] * 3
    assert pooled[2]["reason"] == f"legal on {ARCH}, unscored: no module"


def test_the_cached_record_is_the_same_bytes_for_any_worker_count(stubbed, tmp_path, monkeypatch):
    records = {}
    for workers in (1, 3):
        fresh(monkeypatch)
        cache = tmp_path / f"cache-{workers}"
        cache_in(cache, monkeypatch)
        coverage.matrix(ARCH, workers=workers)
        coverage.variant_rows(ARCH, workers=workers)
        records[workers] = {path.name: path.read_bytes() for path in sorted(cache.iterdir())}
    assert records[1] == records[3] and len(records[1]) == 2
    # a caller with another count is served from the cache, and nothing is probed
    rows = coverage._MATRIX[ARCH]
    fresh(monkeypatch)
    stubbed.unlink()
    assert coverage.matrix(ARCH, workers=2) == rows and not stubbed.exists()


def test_a_worker_count_is_claimed_only_while_probes_run(stubbed, tmp_path, monkeypatch):
    monkeypatch.setattr(
        coverage,
        "_forms_of",
        lambda row: {"NN": stub_forms(row["type"], "NN")} if row["served"] else {},
    )
    claims = {"open": 0, "most": 0, "made": 0}

    @contextlib.contextmanager
    def slots(count=3):
        claims["open"] += 1
        claims["made"] += 1
        claims["most"] = max(claims["most"], claims["open"])
        try:
            yield count
        finally:
            claims["open"] -= 1

    serial = coverage.matrix(ARCH), coverage.variant_rows(ARCH)
    fresh(monkeypatch)
    stubbed.unlink()
    cache_in(tmp_path / "cache", monkeypatch)
    # a cold cache takes one claim for the matrix, then one for the variants, never both at once
    assert coverage.variant_rows(ARCH, workers=slots) == serial[1]
    assert coverage.matrix(ARCH, workers=slots) == serial[0]
    assert claims == {"open": 0, "most": 1, "made": 2}
    assert os.getpid() not in {entry["pid"] for entry in entries(stubbed)}
    # memoized, then read from the cache, so nothing is claimed
    assert coverage.matrix(ARCH, workers=slots) == serial[0]
    fresh(monkeypatch)
    assert coverage.variant_rows(ARCH, workers=slots) == serial[1]
    assert claims["made"] == 2
    # a claim of one slot probes in the calling process
    fresh(monkeypatch)
    coverage.set_cache_dir(None)
    stubbed.unlink()
    assert coverage.matrix(ARCH, workers=lambda: slots(1)) == serial[0]
    assert {entry["pid"] for entry in entries(stubbed)} == {os.getpid()} and claims["made"] == 3


def test_probe_processes_run_under_the_callers_rules_and_count_in_its_audit(
    stubbed, tmp_path, monkeypatch
):
    opened = tmp_path / "work" / "note.txt"
    opened.parent.mkdir()
    opened.write_text("x")
    monkeypatch.setenv(stubs.OPEN, str(opened))
    audit = tmp_path / "audit.json"
    began = workers_started(tmp_path, monkeypatch)
    active = guard.LibraryFree(
        denied_roots=[tmp_path / "denied"], allowed_roots=[opened.parent], log_path=audit
    )
    with active:
        coverage.matrix(ARCH, workers=2)
        coverage.variant_rows(ARCH, workers=2)
    log = entries(stubbed)
    assert all(e["denied"] == active.denied and e["allowed"] == active.allowed for e in log)
    pids = {entry["pid"] for entry in log}
    # The audit lists the processes that started, each noted by itself, and no other. One
    # that got no probe is among them, and this process is not.
    assert os.getpid() not in began() and pids <= began() and 2 <= len(began()) <= 4
    assert set(active.children) == began()
    report = json.loads(audit.read_text())
    children = report["child_processes"]
    assert [child["pid"] for child in children] == sorted(began())
    assert all(child["complete"] is True for child in children)
    probed = [child for child in children if child["pid"] in pids]
    assert all(c["events_checked"] > 0 and c["distinct_paths"] > 0 for c in probed)
    assert report["clean"] is True and report["violations"] == []
    assert report["events_checked"] >= sum(child["events_checked"] for child in children)
    assert str(opened) in report["paths"]  # opened by the probe processes only
    # a serial enumeration adds no child processes to the audit
    assert "child_processes" not in guard.LibraryFree().report()


@pytest.mark.parametrize("workers", [1, 2])
def test_a_refused_read_fails_the_enumeration_for_any_worker_count(
    stubbed, tmp_path, monkeypatch, workers
):
    rows = coverage.matrix(ARCH)  # while no library is in reach
    fresh(monkeypatch)
    library = denied_library(tmp_path, monkeypatch)
    cache_in(tmp_path / "cache", monkeypatch)
    began = workers_started(tmp_path, monkeypatch)
    # A probe process says that it tried to read a kernel library; this process, that its
    # guard refused a read while it enumerated.
    path = re.escape(str(library))
    why = {
        kind: (
            f"probe process tried to read an existing kernel library: {path}"
            if workers == 2
            else f"guard refused a read while the {kind} of {ARCH} was enumerated: {path}$"
        )
        for kind in ("matrix", "variants")
    }

    def in_probe_processes(violations):
        """Whether each refusal is a probe process's own and never this process's."""
        pids = {refused.get("pid") for refused in violations}
        return bool(violations) and os.getpid() not in pids and pids <= began()

    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        # The stub, like a real probe, turns the refused read into a verdict; the audit does not.
        with pytest.raises(coverage.CoverageError, match=why["matrix"]):
            coverage.matrix(ARCH, workers=workers)
        assert coverage._MATRIX == {}
        assert active.violations  # the matrix's own refusals are in the audit
        assert in_probe_processes(active.violations) is (workers == 2)
        monkeypatch.setattr(coverage, "_MATRIX", {ARCH: rows})
        counted, matrix_pool = len(active.violations), began()
        with pytest.raises(coverage.CoverageError, match=why["variants"]):
            coverage.variant_rows(ARCH, workers=workers)
        # The variants' own refusals, from the processes their pool started.
        late = active.violations[counted:]
        assert late and in_probe_processes(late) is (workers == 2)
        if workers == 2:
            assert {refused["pid"] for refused in late} <= began() - matrix_pool
    assert coverage._VARIANTS == {}
    assert not (tmp_path / "cache").exists()  # nothing was cached either
    assert {refused["path"] for refused in active.violations} == {str(library)}
    assert all(("pid" in refused) is (workers == 2) for refused in active.violations)
    assert in_probe_processes(active.violations) is (workers == 2)
    assert active.report()["clean"] is False
    assert multiprocessing.active_children() == []
    # A clean enumeration is cached, and a caller with another count reads it without a probe.
    monkeypatch.delenv(stubs.OPEN)
    fresh(monkeypatch)
    assert coverage.matrix(ARCH, workers=workers) == rows
    monkeypatch.setenv(stubs.OPEN, str(library))
    fresh(monkeypatch)
    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as later:
        assert coverage.matrix(ARCH, workers=3 - workers) == rows
    assert later.violations == []


def test_probe_processes_refuse_library_paths_without_a_session_guard(
    stubbed, tmp_path, monkeypatch
):
    denied_library(tmp_path, monkeypatch)
    cache_in(tmp_path / "cache", monkeypatch)
    with pytest.raises(coverage.CoverageError, match="existing kernel library.*library.yaml"):
        coverage.matrix(ARCH, workers=2)
    assert coverage._MATRIX == {} and multiprocessing.active_children() == []
    assert not (tmp_path / "cache").exists()  # the refused enumeration is not cached either


@pytest.mark.parametrize("kind", ["dies", "sleeps"])
def test_a_refusal_is_counted_when_its_process_dies_or_is_stopped(
    stubbed, tmp_path, monkeypatch, kind
):
    library = denied_library(tmp_path, monkeypatch, only=kind)
    table = {name: stubs.KEYS[name] for name in ("excluded", kind)}
    monkeypatch.setattr(coverage, "candidates", lambda: table)

    def progress(message):
        if kind == "sleeps" and message.startswith("checked TensileLite support for excluded"):
            until(lambda: len(entries(stubbed)) == 2)  # the sleeper has been refused its read
            raise Cancelled("the server stopped this job")

    with guard.LibraryFree(denied_roots=[tmp_path / "denied"]) as active:
        with pytest.raises(Cancelled if kind == "sleeps" else coverage.CoverageError):
            coverage.matrix(ARCH, progress, workers=2)
        session = attest.session(active)
    culprit = next(entry["pid"] for entry in entries(stubbed) if entry["label"] == kind)
    # It never returned a result, so the refusal comes from its journal.
    assert [(r["path"], r["pid"]) for r in active.violations] == [(str(library), culprit)]
    assert session["status"] == "guarded" and session["violations"] == 1
    assert active.children[culprit]["violations"] == 1
    assert all(child["complete"] is False for child in active.children.values())
    assert active.report()["clean"] is False
    assert coverage._MATRIX == {} and gone({culprit})
    assert multiprocessing.active_children() == []


def test_a_probe_process_that_dies_fails_the_enumeration(stubbed, monkeypatch):
    table = dict(stubs.LABELS, dies=stubs.KEYS["dies"])
    monkeypatch.setattr(coverage, "candidates", lambda: table)
    # The error is ProbeDied, which is what lets the form probes isolate a form.
    with pytest.raises(coverage.ProbeDied, match="probe process died"):
        coverage.matrix(ARCH, workers=2)
    assert coverage._MATRIX == {}
    assert multiprocessing.active_children() == []
    log = entries(stubbed)  # the probe that ends its process did start
    assert any(entry["label"] == "dies" and entry["layout"] == "NN" for entry in log)
    assert gone({entry["pid"] for entry in log})


def test_a_probes_error_is_raised_as_the_serial_enumeration_raises_it(stubbed, monkeypatch):
    table = dict(stubs.LABELS, raises=stubs.KEYS["raises"])
    monkeypatch.setattr(coverage, "candidates", lambda: table)
    for workers in (1, 2):
        with pytest.raises(ValueError, match="no verdict for raises NN"):
            coverage.matrix(ARCH, workers=workers)
        assert coverage._MATRIX == {}
    assert multiprocessing.active_children() == []


def test_cancelling_stops_the_probe_processes(stubbed, monkeypatch):
    table = {name: stubs.KEYS[name] for name in ("excluded", "sleeps", "sleeps-2")}
    monkeypatch.setattr(coverage, "candidates", lambda: table)

    def progress(message):
        if message.startswith("checked TensileLite support for excluded"):
            until(lambda: len(entries(stubbed)) == 3)  # both sleepers are running
            raise Cancelled("the server stopped this job")

    began = time.monotonic()
    with guard.LibraryFree() as active, pytest.raises(Cancelled):
        coverage.matrix(ARCH, progress, workers=3)
    assert time.monotonic() - began < PATIENCE  # the sleepers would take ten minutes
    pids = {entry["pid"] for entry in entries(stubbed)}
    assert len(pids) >= 2 and gone(pids)
    assert multiprocessing.active_children() == [] and coverage._MATRIX == {}
    # Every process that started is in the audit, none of them complete; the probe that
    # finished reported what it checked, the ones that were stopped did not.
    assert pids <= set(active.children)
    assert all(child["complete"] is False for child in active.children.values())
    finished = {entry["pid"] for entry in entries(stubbed, ended=True)}
    assert {pid for pid, child in active.children.items() if child["events_checked"]} == finished


def test_a_cancelled_job_stops_probes_that_have_not_ended(stubbed, monkeypatch):
    """Waiting for a probe reports every WAIT_NOTICE_S, and that is where a cancelled job stops."""
    monkeypatch.setattr(discovery, "WAIT_NOTICE_S", 0.05)
    table = {name: stubs.KEYS[name] for name in ("sleeps", "sleeps-2")}
    monkeypatch.setattr(coverage, "candidates", lambda: table)

    def progress(message):
        waiting = f"checking TensileLite support on {ARCH}: 0 of 2 data types done"
        if message == waiting and len(entries(stubbed)) == 2:
            raise Cancelled("the server stopped this job")

    with pytest.raises(Cancelled):
        coverage.matrix(ARCH, progress, workers=2)
    assert gone({entry["pid"] for entry in entries(stubbed)}) and coverage._MATRIX == {}
    # the variants of types whose probes never end
    table = {name: stubs.KEYS[name] for name in ("lingers", "lingers-2")}
    stubbed.unlink()

    def lingering():
        return [entry for entry in entries(stubbed) if entry["layout"] == "variants"]

    def progress(message):
        if message == f"probed the variants of 0 of 2 types on {ARCH}" and len(lingering()) == 2:
            raise Cancelled("the server stopped this job")

    with pytest.raises(Cancelled):
        coverage.variant_rows(ARCH, progress, workers=2)
    assert gone({entry["pid"] for entry in lingering()}) and coverage._VARIANTS == {}
    assert multiprocessing.active_children() == []


def test_cancelling_during_the_variants_stops_their_processes(stubbed, monkeypatch):
    table = {name: stubs.KEYS[name] for name in ("served", "lingers", "lingers-2")}
    monkeypatch.setattr(coverage, "candidates", lambda: table)
    messages = []

    def progress(message):
        messages.append(message)
        if message.startswith("probed the variants of 1 of 3"):
            raise Cancelled("the server stopped this job")

    with pytest.raises(Cancelled):
        coverage.variant_rows(ARCH, progress, workers=3)
    assert coverage._VARIANTS == {} and ARCH in coverage._MATRIX
    # progress reaches the nested matrix call
    assert f"checking TensileLite support for served on {ARCH}" in messages
    pids = {entry["pid"] for entry in entries(stubbed) if entry["layout"] == "variants"}
    assert pids and gone(pids) and multiprocessing.active_children() == []


def test_cancelling_stops_what_a_probe_started(stubbed, monkeypatch):
    table = {name: stubs.KEYS[name] for name in ("excluded", "spawns")}
    monkeypatch.setattr(coverage, "candidates", lambda: table)

    def started_by_the_probe():
        return {entry["child"] for entry in entries(stubbed) if "child" in entry}

    def progress(message):
        if message.startswith("checked TensileLite support for excluded"):
            until(started_by_the_probe)
            raise Cancelled("the server stopped this job")

    with pytest.raises(Cancelled):
        coverage.matrix(ARCH, progress, workers=2)
    # the tool the probe was running is gone too, not left to finish on its own
    assert len(started_by_the_probe()) == 1 and gone(started_by_the_probe())
    assert gone({entry["pid"] for entry in entries(stubbed)})
    assert multiprocessing.active_children() == []


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_the_coverage_cli_runs_the_importable_module(monkeypatch):
    """As ``__main__`` the module is a second copy. Its preflight answer and its CoverageError
    would not be the ones discovery and the probe processes use."""
    calls = []
    monkeypatch.setattr(coverage, "main", lambda argv=None: calls.append(argv) or 0)
    # The second copy registers its own MX forms as it loads. That ends with this test, or
    # every later listing of forms in this process would be made for another owner.
    monkeypatch.setattr(axes, "OWNERS", dict(axes.OWNERS))
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("kintsugi.advisor.zeroshot.coverage", run_name="__main__")
    assert stop.value.code == 0 and calls == [None]


def test_each_types_forms_are_probed_in_a_probe_process_of_its_own(monkeypatch):
    """The real ``coverage.variants``, with the pool and the form probes faked in process."""
    rows = [
        {"type": name, "key": ["S"] * 4, "layouts": {"NN": {"status": "served"}}} for name in "abc"
    ]
    monkeypatch.setattr(
        coverage, "_forms_of", lambda row: {"NN": [row["type"]]} if row["type"] != "c" else {}
    )
    monkeypatch.setattr(
        coverage,
        "_variants_of",
        lambda arch, row, forms, unowned, evidence: [{"type": row["type"], "forms": forms}],
    )
    monkeypatch.setattr(coverage, "_SCORER", {ARCH: {"available": True}})
    seen = []

    def each(workers, function, calls, setup=None, args=(), tick=None):
        seen.append((workers, function, setup, args, len(calls)))
        tick(0, 1)
        found = [function(*call) for call in calls]
        tick(1, 1)
        return found

    monkeypatch.setattr(discovery, "each", each)
    messages = []
    found = coverage.variants(ARCH, rows, 2, messages.append)
    assert [entry["type"] for entry in found] == ["a", "b"]  # row order; "c" is served nowhere
    one = (1, coverage._variants_of, discovery.adopt_preflight, (ARCH, {"available": True}), 1)
    assert seen == [one, one]
    assert sorted(messages) == sorted(
        f"{word} the problem-type variants of {name} on {ARCH}"
        for name in "ab"
        for word in ("checking", "checked")
    )

    def cancelled(message):
        raise Cancelled("the server stopped this job")

    # a cancelled job stops at the first report; the type that had not started is dropped
    with pytest.raises(Cancelled):
        coverage.variants(ARCH, rows, 1, cancelled)
    assert len(seen) in (3, 4)


def test_variants_split_by_row_are_the_serial_variants(monkeypatch):
    """The real ``coverage.variants`` down to each form's row, for any worker count. Only the
    forms listed, the kernel search of one form and the pool's processes are faked."""
    import concurrent.futures

    amax = axes.Form("OutputAmaxD", "amax", {"OutputAmaxD": True})
    scale = axes.Form("UseScaleCD", "scale", {"UseScaleCD": True}, via="a request")
    grouped = axes.Form("GroupedGemm", "grouped", {"GroupedGemm": True})
    listed = {  # each type's own forms, per layout
        ("a", "NN"): [amax],
        ("a", "TN"): [amax, scale],
        ("b", "NN"): [grouped, amax],
        ("d", "NN"): [scale],
    }

    def variant(arch, row, form, layout, instruction, fixed_kernel=False):
        status = "scoped" if form.cls == "scale" or row["type"] == "b" else "refused"
        pins = {"DepthU": 8} if form.cls == "scale" else None
        return status, f"{arch} {row['type']} {form.name} {layout} {instruction}", pins

    def refused(mac_a, mac_b, compute, xdl=False):
        return {"a rule": 2} if mac_a == "A" else {}

    monkeypatch.setattr(axes, "forms", lambda label, layout: list(listed[(label, layout)]))
    monkeypatch.setattr(axes, "api_refused", refused)
    monkeypatch.setattr(coverage, "_variant", variant)
    monkeypatch.setattr(coverage, "_SCORER", {ARCH: {"available": True}})
    seen, threads_ = [], []

    def each(workers, function, calls, setup=None, args=(), tick=None):
        seen.append((workers, function, setup, args, calls))
        tick(0, len(calls))
        found = [function(*call) for call in calls]
        tick(len(calls), len(calls))
        return found

    class Threads(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, max_workers=None, **options):
            threads_.append(max_workers)  # the types probed at once
            super().__init__(max_workers=max_workers, **options)

    monkeypatch.setattr(discovery, "each", each)
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Threads)

    def row(name, **layouts):
        return {
            "type": name,
            "key": [name.upper()] * 4,
            "ranked_by_origami": name == "a",
            "kernel_family": {"matrix_instruction": [16, 16, 4, 1]},
            "layouts": {layout: {"status": status} for layout, status in layouts.items()},
        }

    rows = [
        row("a", NN="served", NT="gap", TN="served"),
        row("b", NN="served"),
        row("c", NN="gap"),
        row("d", NN="served"),
    ]

    def entry(name, variant, cls, status, layouts, mi, **extra):
        return {
            "type": name,
            "variant": variant,
            "class": cls,
            "label": f"{name}+{variant}",
            "layouts": dict.fromkeys(layouts, status),
            "reasons": {layout: f"{ARCH} {name} {variant} {layout} {mi}" for layout in layouts},
            "status": status,
            **extra,
        }

    mi = [16, 16, 4, 1]
    pinned = {"via": "a request", "pins": {"TN": {"DepthU": 8}}}
    expected = [
        entry("a", "OutputAmaxD", "amax", "refused", ("NN", "TN"), mi),
        entry("a", "UseScaleCD", "scale", "scoped", ("TN",), mi, **pinned),
        {
            "type": "a",
            "variant": "DataTypeA=*+DataTypeB=*",
            "class": "conversion",
            "layouts": {"NN": "unreachable", "TN": "unreachable"},
            "reasons": dict.fromkeys(("NN", "TN"), "2 storage pairs: a rule"),
            "count": 2,
            "status": "unreachable",
        },
        # not scored by Origami, so probed without an instruction
        entry("b", "GroupedGemm", "grouped", "scoped", ("NN",), None),
        entry("b", "OutputAmaxD", "amax", "scoped", ("NN",), None),
        entry("d", "UseScaleCD", "scale", "scoped", ("NN",), None, via="a request"),
    ]
    expected[-1]["pins"] = {"NN": {"DepthU": 8}}
    unowned = "mx" not in axes.OWNERS
    given = copy.deepcopy((rows, listed))  # what the enumeration is handed, to see it unchanged
    forms = {
        "a": {"NN": [amax], "TN": [amax, scale]},
        "b": {"NN": [grouped, amax]},
        "d": {"NN": [scale]},
    }

    def dispatched(names="abd"):
        """One probe process per type with a served layout, given the type's own row and the
        forms of its served layouts; a type served nowhere gets none."""
        found = sorted(seen, key=lambda call: call[4][0][1]["type"])
        seen.clear()
        setup = (ARCH, {"available": True})
        assert (rows, listed) == given  # the matrix rows and the forms are only read
        by_name = {item["type"]: item for item in given[0]}
        return found == [
            (
                1,
                coverage._variants_of,
                discovery.adopt_preflight,
                setup,
                [(ARCH, by_name[name], forms[name], unowned, True)],
            )
            for name in names
        ]

    serial = coverage.variants(ARCH, rows)
    assert serial == expected and dispatched() and threads_ == [1]
    messages = []
    assert coverage.variants(ARCH, rows, 2, messages.append) == serial and dispatched()
    assert coverage.variants(ARCH, rows, 8) == serial and dispatched()
    assert threads_ == [1, 2, 3]  # the worker count, and no more than the types to probe
    three = []
    assert coverage.variants(ARCH, rows, 3, three.append) == serial and dispatched()
    assert threads_.pop() == 3 and sorted(three) == sorted(messages)
    assert sorted(messages) == sorted(
        f"{word} the problem-type variants of {name} on {ARCH}"
        for name in "abd"
        for word in ("checking", "checked")
    )
    # one row gives the same rows for any worker count, from one process
    assert coverage.variants(ARCH, rows[:1], 3) == expected[:3] and dispatched("a")
    assert coverage.variants(ARCH, rows[:1]) == expected[:3] and dispatched("a")
    assert coverage.variants(ARCH, rows[2:3], 3) == [] and not seen and threads_ == [1, 2, 3, 1, 1]


# --- a job -----------------------------------------------------------------------------------

SCOPE = ("served-2", "slow-served", "served")  # as requested, neither sorted nor in table order
STUB_FORMS = (("UseScaleCD", "scoped"), ("UseScaleAB=Vector", "refused"))  # stubs.variants


def stub_forms(label, layout):
    """``axes.forms`` of a stub type, the two forms ``stubs.variants`` gives a served one."""
    return [
        axes.Form("UseScaleCD", "scale", {"UseScaleCD": True}),
        axes.Form("UseScaleAB=Vector", "scale", {"UseScaleAB": "Vector"}),
    ]


@pytest.mark.parametrize("job_workers", [None, 1], ids=["job-workers-auto", "one-job-worker"])
@pytest.mark.parametrize(
    "scope,gate_kind",
    [
        (None, "fake"),
        (SCOPE, "fake"),
        (SCOPE, "real"),
        pytest.param(SCOPE, "real, headers read", marks=needs_generator),
    ],
    ids=["architecture", "scope", "scope-real-gate", "scope-real-gate-headers"],
)
def test_a_job_is_the_same_for_any_discovery_worker_count(
    tmp_path, monkeypatch, request, scope, gate_kind, job_workers
):
    """With ``job_workers`` None the job uses its own worker count, which then also probes the
    forms of a build with one discovery worker. With 1, every probe of that build is in this
    process."""
    fakes.install(monkeypatch, arch=ARCH)
    log = request.getfixturevalue("stubbed")
    real_gate = gate_kind != "fake"
    if real_gate:
        # The real gate, so that the job holds the scope and the forms discovery returned.
        # Only its reading of the fake workers' logic files is replaced, and the forms it
        # expects of a stub type are those the stub probes return.
        monkeypatch.setattr(coverage, "report", REAL_REPORT)
        monkeypatch.setattr(coverage, "artifact_problem", lambda *arguments: None)
        monkeypatch.setattr(axes, "forms", stub_forms)
    if gate_kind == "real":
        # No generator is needed, because the fake files' headers are not read. A stub form row
        # names no label, so no header could admit it.
        monkeypatch.setattr(coverage, "accepted_headers", lambda libraries: {})
    gate, gated = coverage.report, []

    def report(arch, rows=None, libraries=None, **options):
        gated.append(options["variant_list"])  # what discovery handed to the gate
        return gate(arch, rows, libraries, **options)

    monkeypatch.setattr(coverage, "report", report)
    jobs, requested = {}, []
    for workers in (1, 3):
        fresh(monkeypatch)
        out = tmp_path / f"job-{workers}"
        requested.append(list(scope) if scope else None)
        result = driver.build_all(
            ARCH,
            out,
            progress=lambda message: None,
            types=requested[-1],
            workers=job_workers,
            discovery_workers=workers,
            attestation=lambda: {"status": "guarded", "violations": 0},
        )
        document = json.loads(json.dumps(result, default=str).replace(str(out), "<out>"))
        frozen = document.pop("freeze")
        assert requested[-1] == (list(SCOPE) if scope else None)  # the request is not changed
        assert document["scope"]["all_types"] is (scope is None)
        # Times; the freeze's own digest covers its timestamp.
        assert document.pop("elapsed_s") >= 0 and "discovery" in document.pop("timing")
        # Records and audits name their job directory, so only the logic files hash the same.
        document["written"] = {
            name: sha256 if name.endswith(".yaml") else "names its job directory"
            for name, sha256 in document["written"].items()
        }
        files = {
            path.relative_to(out).as_posix(): path.read_bytes() for path in out.rglob("*.yaml")
        }
        sealed = out / freeze.FORMS  # the form rows of the gate, which only a real gate has
        assert sealed.exists() is real_gate
        rows = json.loads(sealed.read_text()) if real_gate else None
        jobs[workers] = (document, frozen["list_digest"], files, gated[-1], rows)
        form_pids = {entry["pid"] for entry in entries(log) if entry["layout"] == "variants"}
        pids = {entry["pid"] for entry in entries(log) if entry["layout"] != "variants"}
        assert pids and form_pids
        assert (pids == {os.getpid()}) is (workers == 1)  # the matrix, in this process or not
        assert (os.getpid() in pids) is (workers == 1)
        assert (os.getpid() in (pids | form_pids)) is (workers == 1)  # any probe at all
        if job_workers == 1:  # and the forms
            assert (form_pids == {os.getpid()}) is (workers == 1)
            assert (os.getpid() in form_pids) is (workers == 1)
        # the gate reconciles the forms of the whole architecture, so every type was probed
        probed = {entry["label"] for entry in entries(log) if entry["layout"] == "variants"}
        assert probed == set(stubs.LABELS)
        log.unlink()
    assert jobs[1] == jobs[3]
    document, _, files, forms, rows = jobs[3]
    assert document["verdict"] == {"status": "checks_passed", "reasons": []}
    served = ["slow-served", "served", "mixed", "served-2", "served-3"]  # table order
    mine = ["slow-served", "served", "served-2"] if scope else served
    in_scope = ["served", "served-2", "slow-served"] if scope else sorted(served)
    assert document["scope"] == {"all_types": not scope, "types": in_scope}
    assert document["scope"]["all_types"] is (scope is None)
    assert [row["type"] for row in document["served_types"]] == mine
    assert [(row["type"], row["variant"], row["status"]) for row in forms] == [
        (label, variant, status) for label in served for variant, status in STUB_FORMS
    ]
    # four layouts of each type; "mixed" is served in NN only
    libraries = 3 * 4 if scope else 4 * 4 + 1
    assert len(files) == len(document["libraries"]) == libraries
    assert sum(name.endswith(".yaml") for name in document["written"]) == libraries
    built = [(row["type"], row["layout"]) for row in document["libraries"]]
    assert sorted(built) == sorted(
        (label, layout)
        for label in mine
        for layout in (("NN",) if label == "mixed" else stubs.LAYOUTS)
    )
    if not real_gate:
        return
    gate = document["coverage"]
    assert gate["passes"] and gate["scope"] == "subset" and gate["requested"] == in_scope
    assert gate["reasons"] == [] and gate["kind"] == "gate"
    assert len(gate["required"]) == len(gate["covered"]) == 3 * 4 and gate["uncovered"] == []
    assert gate["covered"] == gate["required"]
    assert sorted(map(tuple, gate["required"])) == sorted(built)
    # The scope's own form rows, sealed in the job; the counts are theirs.
    assert gate["variants"]["rows_file"] == freeze.FORMS and "rows" not in gate["variants"]
    assert [(row["type"], row["variant"], row["status"]) for row in rows] == [
        (label, variant, status) for label in mine for variant, status in STUB_FORMS
    ]
    assert rows == [row for row in forms if row["type"] in SCOPE]
    assert gate["variants"]["counts"] == {
        "scoped": 3,
        "refused": 3,
        "unresolved": 0,
        "unreachable": 0,
    }
    # The whole architecture is still judged. A scoped form of each of the five served
    # types has no library, and the stub probes answer for NN only.
    assert gate["variants"]["unserved"]["count"] == 5
    assert gate["variants"]["missing"]["count"] == 2 * 3 * 4
    assert gate["variants"]["unreasoned"]["count"] == gate["variants"]["unresolved"]["count"] == 0
    assert not gate["architecture_complete"]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_build_whose_variants_cannot_be_probed_writes_no_library(
    tmp_path, monkeypatch, request, workers
):
    fakes.install(monkeypatch, arch=ARCH)
    request.getfixturevalue("stubbed")
    denied_library(tmp_path, monkeypatch, only="served variants")
    out = tmp_path / "work" / "job"
    rules = dict(denied_roots=[tmp_path / "denied"], allowed_roots=[tmp_path / "work"])
    with guard.LibraryFree(**rules) as active:
        with pytest.raises(coverage.CoverageError, match="library.yaml"):
            driver.build_all(ARCH, out, progress=lambda message: None, discovery_workers=workers)
    # The variants are probed before any library is synthesized, so none is left without a record.
    assert not list(out.rglob("*.yaml")) and not (out / "zero-shot-job.json").exists()
    assert len(active.violations) == 1 and ARCH in coverage._MATRIX


# --- the MCP server --------------------------------------------------------------------------


class Replies:
    """The server's output stream. Holds every reply, decoded, in the order it was sent."""

    def __init__(self):
        self.replies = []

    def write(self, data):
        self.replies.append(json.loads(data))

    def flush(self):
        pass

    def answered(self, identifier):
        return any(isinstance(r, dict) and r["id"] == identifier for r in self.replies)


def tool_call(identifier, name, **arguments):
    params = {"name": name, "arguments": arguments}
    return {"jsonrpc": "2.0", "id": identifier, "method": "tools/call", "params": params}


def line(message):
    return json.dumps(message).encode() + b"\n"


def blocking_server(tmp_path, monkeypatch, version="2025-06-18"):
    """Returns ``(server, finished job, taken, release)``. The server's parse tool blocks until
    ``release`` is set, as a caller waiting for a discovery does, and notes each call in
    ``taken``."""
    server = server_module.Server(tmp_path)
    hello = {"protocolVersion": version, "capabilities": {}}
    hello["clientInfo"] = {"name": "test", "version": "1"}
    server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": hello})
    job = server.jobs.start("test", lambda job: {"answer": 42}, wait=PATIENCE)
    taken, release, real = [], threading.Event(), server.handlers.call

    def call(name, arguments, listener=None):
        if name == "kintsugi_parse_request":
            taken.append(1)
            assert release.wait(PATIENCE)
            return {"ready": False}
        return real(name, arguments, listener)

    monkeypatch.setattr(server.handlers, "call", call)
    return server, job, taken, release


def test_a_job_poll_is_answered_while_every_call_thread_is_taken(tmp_path, monkeypatch):
    server, job, taken, release = blocking_server(tmp_path, monkeypatch)
    output = Replies()

    def requests():
        for index in range(server_module.MAX_WORKERS):
            yield line(tool_call(index + 1, "kintsugi_parse_request", description="x"))
        until(lambda: len(taken) == server_module.MAX_WORKERS)
        yield line(tool_call(100, "kintsugi_job", job_id=job.id))
        # a poll that waits needs a call thread
        yield line(tool_call(101, "kintsugi_job", job_id=job.id, wait_seconds=1))
        until(lambda: output.answered(100))
        yield line(tool_call(102, "kintsugi_job", job_id="unknown"))
        release.set()

    server.serve(requests(), output)
    order = [reply["id"] for reply in output.replies]
    assert order[:2] == [100, 102] and sorted(order[2:]) == [*range(1, 9), 101]
    poll = output.replies[0]["result"]
    assert poll["structuredContent"]["state"] == "succeeded" and not poll.get("isError")
    assert poll["structuredContent"]["result"] == {"answer": 42}
    assert output.replies[1]["result"]["isError"]


def test_a_job_poll_is_answered_while_a_batch_holds_a_long_call(tmp_path, monkeypatch):
    server, job, taken, release = blocking_server(tmp_path, monkeypatch, "2025-03-26")
    output = Replies()
    batch = [
        tool_call(1, "kintsugi_parse_request", description="x"),
        tool_call(2, "kintsugi_job", job_id=job.id),
    ]

    def requests():
        yield line(batch)
        until(lambda: len(taken) == 1)
        yield line(tool_call(100, "kintsugi_job", job_id=job.id))
        until(lambda: output.answered(100))
        yield line([tool_call(3, "kintsugi_job", job_id=job.id)])  # nothing in it can block
        release.set()

    server.serve(requests(), output)
    first, quick, slow = output.replies
    assert first["id"] == 100 and first["result"]["structuredContent"]["state"] == "succeeded"
    assert [reply["id"] for reply in quick] == [3]  # answered by the reader, before the release
    assert [reply["id"] for reply in slow] == [1, 2]  # still one reply for the batch
    assert slow[1]["result"]["structuredContent"]["result"] == {"answer": 42}


# --- the real generator ----------------------------------------------------------------------


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_real_probes_in_worker_processes_give_the_serial_rows(monkeypatch):
    table = coverage.candidates()
    excluded = next(label for label, row in table.items() if coverage._rule(REAL_ARCH, row))
    chosen = {"f16->f16/f32", "f32->f32/f32", excluded}
    subset = {label: row for label, row in table.items() if label in chosen}
    monkeypatch.setattr(coverage, "candidates", lambda: subset)
    serial = coverage._compute_matrix(REAL_ARCH, None)
    pooled = coverage._compute_matrix(REAL_ARCH, None, 2)
    assert pooled == serial and repr(pooled) == repr(serial)
    assert [row["type"] for row in pooled] == list(subset)
    assert {row["status"] for row in pooled} == {"served", "excluded"}
    assert multiprocessing.active_children() == []
