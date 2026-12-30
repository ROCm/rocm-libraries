# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of the helper processes of a zero-shot library.

A library has the same certificates, counters and records with any number of helpers. The
tests also cover what a dead, failing, denied or cancelled helper does. The helpers are real
spawned processes. The generator is a stub, and TensileLite's where it is available.
"""

import contextlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pytest
from kintsugi.advisor import jobs
from kintsugi.advisor.zeroshot import attest, coverage, driver, freeze, guard, helpers
from kintsugi.advisor.zeroshot import oracle as oracle_module
from kintsugi.advisor.zeroshot import stages as stages_module

from . import helper_cases as cases
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .parallel_harness import stage_facts
from .test_zeroshot import needs_scorer

ARCH = "gfx1201"


def batch():
    """Genomes with refusals, digest ties and repeats; the first ones answer last."""
    genomes = [{"x": x, "sleep": 0.05 if x < 6 else 0.0} for x in range(1, 41)]
    return genomes + [{"x": 4, "sleep": 0.05}, {"x": 9, "sleep": 0.0}, {"x": 11, "twin": True}]


def view(certificates):
    return [(c.legal, c.reasons, c.state, c.digest, c.genome) for c in certificates]


def _alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


# --- the same results for any number of helpers ----------------------------------------------


@pytest.mark.parametrize("count", (1, 2, 4))
def test_derivation_is_the_same_with_any_number_of_helpers(count):
    plain = cases.stub_oracle()
    expected = view(plain.derive_many(batch()))
    more = batch()[30:] + [{"x": x} for x in range(41, 60)] + [{"x": 41}]
    pool = helpers.HelperPool(count)
    try:
        shared = cases.stub_oracle()
        shared.use_helpers(pool)
        local, derive = [], shared._derive
        shared._derive = lambda genome: local.append(genome) or derive(genome)
        found = shared.derive_many(batch())
        assert view(found) == expected
        assert found[3] is found[40]  # a repeated genome is one cached certificate
        # cached, repeated and new genomes together
        assert view(shared.derive_many(more)) == view(plain.derive_many(more))
    finally:
        report = pool.close()
    # each unique genome was derived once, by the owner or by a helper, and never again
    assert 0 < len(local) < shared.derived == plain.derived == len(shared.cache)
    assert (shared.derived, shared.codegens) == (plain.derived, plain.codegens)
    assert list(shared.cache) == list(plain.cache)
    # helpers return what synthesis reads, and no Solution crosses the process boundary
    assert any(c.legal and c.solution is None for c in shared.cache.values())
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0] * count


def test_a_single_uncached_genome_is_derived_by_the_owner():
    pool = helpers.HelperPool(1)
    try:
        shared = cases.stub_oracle()
        shared.use_helpers(pool)
        found = shared.derive_many([{"x": 1}, {"x": 1}])
    finally:
        pool.close()
    assert found[0] is found[1] and found[0].solution is not None and shared.derived == 1


def test_the_owner_keeps_first_genome_wins_and_per_occurrence_refusals():
    np = pytest.importorskip("numpy")
    from kintsugi.advisor.zeroshot import synth

    def library(pool):
        """``Synthesis.add`` on the stub generator, the owner's bookkeeping and nothing else."""
        state = object.__new__(synth.Synthesis)
        state.mode, state.instruction, state.pins, state.train = "mac", None, {}, []
        state.kernels, state.index, state.refused, state.refusals = [], {}, 0, {}
        state.lat = state.adm = state.can = state.util = np.zeros((0, 0))
        state.params = lambda genomes, instruction: [dict(genome) for genome in genomes]
        state._utility = lambda new, sizes: (np.ones((len(new), 1)),) * 3
        state._launchable = lambda admitted: admitted
        state.oracle = cases.stub_oracle()
        if pool is not None:
            state.oracle.use_helpers(pool)
        rows = [state.add(batch()), state.add(batch()[20:] + [{"x": x} for x in range(41, 60)])]
        kernels = [(c.digest, c.genome_compact) for c in state.kernels]
        return rows, kernels, state.index, state.refused, state.refusals, state.oracle.derived

    pool = helpers.HelperPool(3)
    try:
        shared = library(pool)
    finally:
        pool.close()
    plain = library(None)
    assert shared == plain
    # x=4 and the later x=11 derive one state, and the first genome names the kernel
    assert {"x": 4, "sleep": 0.05} in [genome for _, genome in plain[1]]
    assert {"x": 11, "twin": True} not in [genome for _, genome in plain[1]]
    # every refused occurrence counts, x=9 twice in the first batch and once in the second
    assert plain[4]["x=9: a multiple of 3"] == 3


def test_large_calls_and_results_keep_their_order():
    pool = helpers.HelperPool(2)
    try:
        pool.install("echo", cases.echo, 1)
        values = [str(number) * 40000 for number in range(12)]  # each above AHEAD_BYTES
        found = pool.map("echo", values)
    finally:
        pool.close()
    assert len(values[0]) > helpers.AHEAD_BYTES
    assert [value for value, _ in found] == values and len({pid for _, pid in found}) == 2


# --- failures --------------------------------------------------------------------------------


def test_a_helper_that_dies_fails_the_batch_and_the_audit(tmp_path):
    owner = guard.LibraryFree(allowed_roots=[tmp_path], log_path=tmp_path / "audit" / "a_NN.json")
    pool = helpers.HelperPool(2, guard=owner)
    shared = cases.stub_oracle()
    shared.use_helpers(pool)
    genomes = [{"x": 1, "die": True}] + [{"x": x, "sleep": 0.01} for x in range(2, 30)]
    with pytest.raises(helpers.HelperError, match="died while computing"):
        shared.derive_many(genomes)
    assert not shared.cache  # no result of a failed batch is kept
    with pytest.raises(helpers.HelperError, match="takes no more work"):
        shared.derive_many([{"x": 1}, {"x": 2}])
    report = pool.close()
    assert sorted(row["exit"] for row in report["helpers"]) == [0, 3] and not report["clean"]
    assert "died while computing" in report["failed"]
    audit = helpers.fold({"file": str(owner.log_path), "violations": 0, "clean": True}, report)
    assert audit["clean"] is False and audit["helpers_expected"] == 2
    assert "exited with 3" in helpers.unaccounted(audit)


def test_a_helper_function_that_raises_fails_the_batch_and_is_reported():
    pool = helpers.HelperPool(1)
    try:
        shared = cases.stub_oracle()
        shared.use_helpers(pool)
        with pytest.raises(helpers.HelperError, match="helper 1 .* failed: RuntimeError: boom"):
            shared.derive_many([{"x": 1, "boom": True}, {"x": 2}])
    finally:
        report = pool.close()
    # the process ran to its end, so the guard's evidence is whole; the failure is kept apart
    assert report["clean"] and "failed: RuntimeError: boom" in report["failed"]
    assert helpers.fold({"violations": 0, "clean": True}, report)["helpers_failed"]
    with helpers.HelperPool(1) as pool:
        pool.install("broken", cases.broken)
        with pytest.raises(helpers.HelperError, match="set-up failed: ValueError: no set-up"):
            pool.map("broken", [1, 2])
        with pytest.raises(ValueError, match="no helper function"):
            helpers.HelperPool(1).map("missing", [1])
    assert "set-up failed" in pool.report()["failed"] and pool.report()["clean"]
    # A result that leaves the helper and cannot be loaded here fails the batch as well.
    with helpers.HelperPool(1) as pool:
        pool.install("unloadable", cases.unloadable)
        unread = r"helper 1 \(pid \d+\) sent a result that cannot be read: this result does not"
        with pytest.raises(helpers.HelperError, match=unread):
            pool.map("unloadable", [1])
    assert "cannot be read" in pool.report()["failed"] and pool.report()["clean"]


def test_helpers_run_under_the_owner_rules_and_leave_audits(tmp_path):
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "library.yaml").write_text("x: 1\n")
    job = tmp_path / "job"
    job.mkdir()
    (job / "notes.txt").write_text("abc")
    owner = guard.LibraryFree(
        denied_roots=[earlier], allowed_roots=[job], log_path=job / "audit" / "a_NN.json"
    )
    pool = helpers.HelperPool(2, guard=owner)
    pool.install("size", cases.reader)
    assert pool.map("size", [str(job / "notes.txt")] * 4) == [3] * 4
    report = pool.close()
    assert report["clean"] and report["failed"] is None and pool.close() == report
    for row in report["helpers"]:
        audit = json.loads(Path(row["audit"]["file"]).read_text())
        assert audit["clean"] is True and audit["pid"] == row["pid"]
        assert audit["denied_roots"] == owner.denied and audit["allowed_roots"] == owner.allowed
        assert str(job / "notes.txt") in audit["paths"]
    names = sorted(path.name for path in (job / "audit").iterdir())
    assert names == ["a_NN.helper-1.json", "a_NN.helper-2.json"]
    summary = {"file": str(owner.log_path), "violations": 0, "clean": True}
    assert helpers.unaccounted(helpers.fold(summary, report)) is None

    pool = helpers.HelperPool(1, guard=owner)
    pool.install("size", cases.reader)
    with pytest.raises(helpers.HelperError, match="may not read"):
        pool.map("size", [str(earlier / "library.yaml")])
    report = pool.close()
    assert report["helpers"][0]["exit"] == 0 and not report["clean"]
    audit = helpers.fold({"file": str(owner.log_path), "violations": 0, "clean": True}, report)
    assert audit["violations"] == 1 and audit["clean"] is False
    assert helpers.unaccounted(audit) == "the audit of helper 1 is not clean"


def test_an_unstarted_pool_is_clean_and_a_guard_needs_an_audit_path(tmp_path):
    assert helpers.HelperPool(2).close() == {
        "expected": 0,
        "helpers": [],
        "failed": None,
        "clean": True,
    }
    assert helpers.unaccounted({"file": "x", "clean": True}) is None  # no helpers
    with pytest.raises(ValueError, match="audit path"):
        helpers.HelperPool(1, guard=guard.LibraryFree(allowed_roots=[tmp_path]))
    with pytest.raises(ValueError, match="at least one"):
        helpers.HelperPool(0)


def test_a_guarded_process_cannot_start_helpers_outside_its_guard(tmp_path):
    (tmp_path / "secret.txt").write_text("x")
    other = guard.LibraryFree(allowed_roots=[tmp_path], log_path=tmp_path / "other.json")
    with guard.LibraryFree(
        denied_roots=[tmp_path / "denied"], log_path=tmp_path / "owner.json"
    ) as active:
        for pool in (helpers.HelperPool(1), helpers.HelperPool(1, guard=other)):
            with pytest.raises(ValueError, match="need the same guard"):
                pool.install("size", cases.reader)
            assert pool.close() == {"expected": 1, "helpers": [], "failed": None, "clean": False}
        with helpers.HelperPool(1, guard=active) as pool:
            pool.install("size", cases.reader)
            assert pool.map("size", [str(tmp_path / "secret.txt")]) == [1]
    assert (
        helpers.unaccounted(
            helpers.fold(
                {"file": str(active.log_path), "violations": 0, "clean": True}, pool.report()
            )
        )
        is None
    )


# --- cancellation ----------------------------------------------------------------------------


def test_cancellation_stops_the_helpers_and_waits_for_them():
    deadline = time.monotonic() + 0.3
    pool = helpers.HelperPool(3, cancelled=lambda: time.monotonic() > deadline)
    shared = cases.stub_oracle()
    shared.use_helpers(pool)
    with pytest.raises(jobs.Cancelled):
        shared.derive_many([{"x": x, "sleep": 0.05} for x in range(1, 201)])
    report = pool.close()
    assert [row["exit"] for row in report["helpers"]] == [0, 0, 0] and report["failed"] is None
    assert not any(_alive(row["pid"]) for row in report["helpers"])


def test_a_helper_that_does_not_stop_is_killed_once_its_time_is_up(tmp_path, monkeypatch):
    """A helper that stays in a call and ignores the termination request. Closing the pool
    waits ``STOP_SECONDS`` for it (shortened here), terminates it, waits the five seconds a
    terminated helper gets, and kills it, so the test takes about six seconds."""
    marker = tmp_path / "in-the-call"
    with monkeypatch.context() as patch:
        patch.setattr(helpers, "STOP_SECONDS", 0.5)
        # Leaving the pool closes it, also when a line inside fails. That takes about 6 s, the
        # shortened wait, then the 5 s after terminate(). The call is cancelled once it has begun.
        with helpers.HelperPool(1, cancelled=marker.exists) as pool:
            pool.install("stay", cases.staying, str(marker))
            with pytest.raises(jobs.Cancelled, match="the job was cancelled"):
                pool.map("stay", [1])
    report = pool.report()
    (row,) = report["helpers"]
    assert row["pid"] == int(marker.read_text()) and row["exit"] == -signal.SIGKILL
    assert not report["clean"] and report["failed"] is None and not _alive(row["pid"])


OWNER = """
import os
from kintsugi.advisor.zeroshot import helpers
from kintsugi.tests import helper_cases as cases

if __name__ == "__main__":
    pool = helpers.HelperPool(2)
    pool.install("echo", cases.echo, 2)
    print(*sorted({pid for _, pid in pool.map("echo", range(8))}), flush=True)
    os._exit(0)  # no close: the helpers must notice by themselves
"""


def test_helpers_exit_when_their_owner_goes_away(tmp_path):
    script = tmp_path / "owner.py"
    script.write_text(OWNER)
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path)),
    )
    assert done.returncode == 0, done.stderr
    pids = [int(pid) for pid in done.stdout.split()]
    assert len(pids) == 2
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(_alive(pid) for pid in pids):
        time.sleep(0.1)
    assert not any(_alive(pid) for pid in pids)


def test_the_cancellation_event_reaches_library_workers():
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    start = {"initializer": driver._start_worker, "initargs": (stop,)}
    with ProcessPoolExecutor(max_workers=1, mp_context=context, **start) as pool:
        assert pool.submit(cases.stopped).result(120) is False
        with pytest.raises(KeyError), driver._relay(None, stop):
            raise KeyError("the block failed")
        assert pool.submit(cases.stopped).result(120) is True
    flag, stop = threading.Event(), context.Event()
    with pytest.raises(jobs.Cancelled), driver._relay(flag.is_set, stop, period=0.01):
        flag.set()
        assert stop.wait(10)  # relayed while the block is still waiting


# --- the driver's worker ---------------------------------------------------------------------


def _stub_synthesis(monkeypatch, seen):
    """Replace ``synth.synthesize`` with one that derives a stub batch through its helpers."""
    from kintsugi.advisor.zeroshot import synth

    def synthesize(arch, label, layout, out_dir, *, progress, seed=0, **options):
        seen.append(options)
        shared = cases.stub_oracle()
        if "helpers" in options:
            shared.use_helpers(options["helpers"])
            seen.extend(row["pid"] for row in options["helpers"].report()["helpers"])
        if seed == 2:
            monkeypatch.setattr(driver, "_CANCELLED", multiprocessing.get_context("spawn").Event())
            driver._CANCELLED.set()
        found = shared.derive_many([{"x": 1, "die": seed == 1}] + [{"x": x} for x in range(2, 30)])
        if seed == 3:
            raise KeyboardInterrupt
        progress("derived")
        return {"type": label, "layout": layout, "outcome": "built", "digests": view(found)}

    monkeypatch.setattr(synth, "synthesize", synthesize)


def test_a_worker_counts_its_helpers_in_the_library_audit(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    seen = []
    _stub_synthesis(monkeypatch, seen)
    out = tmp_path / "job"
    plain = driver._worker("stub", "a->a/a", "NN", str(out), [], {})
    assert "helpers" not in seen[0] and "helpers" not in plain["file_read_audit"]

    record = driver._worker("stub", "a->a/a", "NT", str(out), [], {"helpers": 2})
    audit = record["file_read_audit"]
    assert record["outcome"] == "built" and record["digests"] == plain["digests"]
    assert audit["clean"] is True and audit["violations"] == 0
    assert audit["helpers_expected"] == 2 and audit["helpers_failed"] is None
    assert [row["exit"] for row in audit["helpers"]] == [0, 0]
    files = sorted(path.name for path in (out / "audit").glob("a_a_a_NT*"))
    assert files == ["a_a_a_NT.helper-1.json", "a_a_a_NT.helper-2.json", "a_a_a_NT.json"]
    assert [Path(row["audit"]["file"]).name for row in audit["helpers"]] == files[:2]
    assert helpers.unaccounted(audit) is None

    failed = driver._worker("stub", "a->a/a", "TN", str(out), [], {"helpers": 2, "seed": 1})
    assert failed["outcome"] == "failed" and failed["error"].startswith("HelperError: helper 1")
    assert failed["file_read_audit"]["clean"] is False
    assert sorted(row["exit"] for row in failed["file_read_audit"]["helpers"]) == [0, 3]
    assert "died while computing" in failed["file_read_audit"]["helpers_failed"]


@pytest.mark.parametrize("exit_by", ["an interrupt in synthesis", "a failed audit write"])
def test_a_worker_stops_its_helpers_however_it_ends(tmp_path, monkeypatch, exit_by):
    pytest.importorskip("numpy")
    seen = []
    _stub_synthesis(monkeypatch, seen)
    out = tmp_path / "job"
    if exit_by == "an interrupt in synthesis":
        error, options = KeyboardInterrupt, {"helpers": 2, "seed": 3}
    else:  # the guard cannot write the owner's audit where a directory is
        (out / "audit" / "a_a_a_NN.json").mkdir(parents=True)
        error, options = IsADirectoryError, {"helpers": 2}
    with pytest.raises(error):
        driver._worker("stub", "a->a/a", "NN", str(out), [], options)
    pool, pids = seen[0]["helpers"], seen[1:]
    assert len(pids) == 2 and not any(_alive(pid) for pid in pids)
    assert [row["exit"] for row in pool.report()["helpers"]] == [0, 0]
    with pytest.raises(helpers.HelperError, match="takes no more work"):
        pool.install("echo", cases.echo, 1)


def test_a_cancelled_worker_stops_and_an_unstarted_one_is_skipped(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    _stub_synthesis(monkeypatch, [])
    out = tmp_path / "job"
    running = driver._worker("stub", "a->a/a", "NN", str(out), [], {"helpers": 2, "seed": 2})
    assert running["outcome"] == "failed" and running["error"].startswith("Cancelled")
    helper_rows = running["file_read_audit"]["helpers"]
    assert [row["exit"] for row in helper_rows] == [0, 0]
    assert not any(_alive(row["pid"]) for row in helper_rows)
    unstarted = driver._worker("stub", "b->b/b", "NN", str(out), [], {"helpers": 2})
    assert unstarted["error"] == "cancelled" and not (out / "b_b_b").exists()


# --- jobs with the real worker and real helpers behind the test matrix and gate --------------


class Threads:
    """The driver's pool on one thread of this process, so that a stubbed synthesis is what
    its worker runs. The driver makes a pool for each library; they share the thread, so the
    libraries run one at a time, in the order they were started."""

    thread = ThreadPoolExecutor(1)

    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        self.initializer, self.initargs = initializer, initargs

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, function, *arguments):
        def call():
            if self.initializer is not None:
                self.initializer(*self.initargs)
            return function(*arguments)

        return Threads.thread.submit(call)


def _job(monkeypatch, fail=None, steps=1, after=None):
    """Patch ``driver.build_all`` to run its real worker on a publishing stub synthesis.

    The synthesis derives through its helpers ``steps`` times and writes the small library of
    ``zeroshot_fakes``. ``fail`` maps a layout to what its helpers do. With ``boom`` a call
    raises, with ``setup`` the set-up fails, and with ``die`` one exits. ``after(record)`` runs
    when a worker has returned. Returns the list the synthesis appends ``(layout, step)`` to.
    """
    from kintsugi.advisor.zeroshot import synth

    fakes.install(monkeypatch)
    monkeypatch.setattr(driver, "ProcessPoolExecutor", Threads)
    monkeypatch.setattr(driver, "_CANCELLED", None)
    fail, steps_done = fail or {}, []

    def synthesize(
        arch,
        label,
        layout,
        out_dir,
        *,
        progress=print,
        helpers=None,
        limits=None,
        seed=20261225,
        generations=40,
        offspring=48,
    ):
        recorder = stages_module.Stages("setup")  # as the real synthesis records its stages
        shared = cases.stub_oracle()
        recorder.counting(lambda: {"derivations": shared.derived})
        if helpers is not None:
            shared.use_helpers(helpers)
            if fail.get(layout) == "setup":
                helpers.install("broken", cases.broken)
                helpers.map("broken", [1, 2])
        for step in range(steps):
            recorder.lap("derive", round=step)
            progress(f"step {step}")
            kind = fail.get(layout)
            genomes = [{"x": 1 + 100 * step, "boom": kind == "boom", "die": kind == "die"}]
            shared.derive_many(
                genomes + [{"x": x + 100 * step, "sleep": 0.02} for x in range(2, 8)]
            )
            steps_done.append((layout, step))
        uids = [fakes.uid(label, layout, index) for index in range(2)]
        text = f"ArchitectureName: {arch}\nSolutions:\n"
        text += "".join(f"- {{SolutionUID: {uid!r}}}\n" for uid in uids)
        logic = Path(out_dir) / f"{arch}_{layout}.yaml"
        logic.write_text(text)
        recorder.close()
        return {
            "timing": recorder.record(),
            "type": label,
            "layout": layout,
            "outcome": "built",
            "kernel_count": 2,
            "logic_file": str(logic),
            "loader_check": {"status": "accepted", "sha256": freeze._sha(logic)},
            "selection_check": {"passes": True},
            "limits": dict(synth.DEFAULT_LIMITS),
            "search": {"seed": seed, "generations": generations, "offspring": offspring},
            "kernels": [{"solution_uid": uid} for uid in uids],
            "generator_derivations": shared.derived,
        }

    monkeypatch.setattr(synth, "synthesize", synthesize)
    if after is not None:
        worker = driver._worker

        def changed(*arguments):
            record = worker(*arguments)
            after(record)
            return record

        monkeypatch.setattr(driver, "_worker", changed)
    return steps_done


GUARDED = {"attestation": lambda: {"status": "guarded", "violations": 0}}


def _saved(out):
    """The job record and the worker records as saved, without times, pids and audits, and
    without the hashes of the files that hold them (``written``). Of the stage records, what
    they measure is left out and the stages themselves stay (``stage_facts``)."""
    text = (out / "zero-shot-job.json").read_text().replace(str(out), "OUT")
    job = json.loads(text)
    for volatile in ("elapsed_s", "freeze", "written"):
        job.pop(volatile, None)
    job["timing"] = stage_facts(job["timing"])
    for row in job["libraries"]:
        row.pop("elapsed_s", None)
    records = {}
    for path in sorted(out.glob("*/record_*.json")):
        record = json.loads(path.read_text().replace(str(out), "OUT"))
        for volatile in ("file_read_audit", "log"):
            record.pop(volatile)
        record["timing"] = stage_facts(record["timing"])
        records[path.name] = record
    return job, records


def test_build_all_gives_every_library_its_helpers(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    plain, seen = fakes.Pool.worker, []

    def worker(*arguments):
        seen.append(arguments[-1])
        return plain(*arguments)

    monkeypatch.setattr(fakes.Pool, "worker", worker)
    default = driver.build_all(ARCH, tmp_path / "default", **GUARDED)
    assert len(seen) == len(default["libraries"]) == 4
    assert not any("helpers" in options for options in seen) and "helpers" not in default["options"]
    del seen[:]
    shared = driver.build_all(ARCH, tmp_path / "shared", helpers=3, **GUARDED)
    # every library's worker is given the count; the job's saved options hold the search only
    assert len(seen) == len(shared["libraries"]) == 4
    assert all(options["helpers"] == 3 for options in seen)
    assert shared["options"] == default["options"]
    assert (
        shared["verdict"] == default["verdict"] and default["verdict"]["status"] == "checks_passed"
    )


def test_a_job_and_its_saved_options_do_not_depend_on_the_helper_count(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    _job(monkeypatch)
    for bad in (-1, 1.5, "2"):
        with pytest.raises(ValueError, match="helpers must be"):
            driver.build_all(ARCH, tmp_path / "bad", helpers=bad)
    assert not (tmp_path / "bad").exists()
    plain = driver.build_all(ARCH, tmp_path / "plain", **GUARDED)
    shared = driver.build_all(ARCH, tmp_path / "shared", helpers=2, **GUARDED)
    assert plain["verdict"] == shared["verdict"] and plain["verdict"]["status"] == "checks_passed"
    assert shared["options"] == plain["options"]
    replayed = driver.search_configuration(shared["options"])  # the saved options are a request
    assert {name: replayed[name] for name in shared["options"]} == shared["options"]
    saved = _saved(tmp_path / "plain")
    assert saved == _saved(tmp_path / "shared")
    # the stages of the job, sealed before its freeze, are compared and not left out
    names = [stage["stage"] for stage in saved[0]["timing"]["stages"]]
    assert names == ["discovery", "provenance", "synthesis", "gate"]
    assert saved[0]["timing"]["stages"][2]["libraries"] == 4
    # and so are those of each of the four libraries, with what each stage derived
    assert sorted(saved[1]) == [f"record_{layout}.json" for layout in ("NN", "NT", "TN", "TT")]
    for record in saved[1].values():
        assert record["timing"]["stages"] == [
            {"stage": "setup", "workers": 1, "native_processes_started": None, "derivations": 0},
            {
                "stage": "derive",
                "workers": 1,
                "round": 0,
                "native_processes_started": None,
                "derivations": record["generator_derivations"],
            },
        ]
        assert record["timing"]["total"]["derivations"] == record["generator_derivations"] > 0
    # the job's solution UIDs are the files', library by library, and no two libraries share one
    uids = []
    for row in shared["libraries"]:
        record = json.loads(
            (Path(row["logic_file"]).parent / f"record_{row['layout']}.json").read_text()
        )
        mine = [kernel["solution_uid"] for kernel in record["kernels"]]
        assert freeze._solution_uids(row["logic_file"]) == mine
        uids += mine
    assert len(set(uids)) == len(uids) == 8
    # every helper is in its library's audit and its audit file is sealed by the freeze
    sealed = json.loads((tmp_path / "shared" / "freeze.json").read_text())["records"]
    assert sum(".helper-" in name for name in sealed) == 8
    assert not any(".helper-" in path.name for path in (tmp_path / "plain" / "audit").iterdir())
    assert freeze.verify(tmp_path / "shared")["status"] == "verified"


def _tamper(kind):
    def after(record):
        if record["layout"] != "TT":
            return
        row = record["file_read_audit"]["helpers"][1]
        path = Path(row["audit"]["file"])
        if kind == "deleted":
            path.unlink()
        elif kind == "not clean":
            path.write_text(json.dumps(dict(json.loads(path.read_text()), clean=False)))
        elif kind == "another process":
            path.write_text(json.dumps(dict(json.loads(path.read_text()), pid=row["pid"] + 1)))
        elif kind == "unreadable":
            path.write_text("{")
        elif kind == "listed under another number":
            row["helper"] = 9
        elif kind == "naming another audit":
            row["audit"] = dict(row["audit"], file=str(path.with_name("elsewhere.json")))

    return after


@pytest.mark.parametrize(
    "kind",
    [
        "deleted",
        "not clean",
        "another process",
        "unreadable",
        "listed under another number",
        "naming another audit",
    ],
)
def test_a_helper_audit_changed_after_its_worker_returned_withdraws_the_job(
    tmp_path, monkeypatch, kind
):
    pytest.importorskip("numpy")
    _job(monkeypatch, after=_tamper(kind))
    result = driver.build_all(ARCH, tmp_path / "job", helpers=2, **GUARDED)
    assert result["file_read_audit"]["all_clean"] is False
    assert all(row["outcome"].startswith("withdrawn") for row in result["libraries"])
    assert result["verdict"]["status"] == "failed" and not (tmp_path / "job" / "FROZEN").exists()
    assert len(list((tmp_path / "job" / "withdrawn-audit").iterdir())) == 4


def test_the_freeze_reconciles_the_helpers_of_each_published_library(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    _job(monkeypatch)
    out = (tmp_path / "job").resolve()
    record = driver._worker(ARCH, "a", "NN", str(out), [], {"helpers": 2})
    row = driver._summary(record)
    assert freeze._reconcile(out, row)["audit"] == "audit/a_NN.json"
    edited = dict(record, file_read_audit=dict(record["file_read_audit"], helpers_expected=3))
    (out / "a" / "record_NN.json").write_text(json.dumps(edited))
    with pytest.raises(freeze.FreezeError, match="a helper's file-read audit"):
        freeze._reconcile(out, row)
    (out / "a" / "record_NN.json").write_text(json.dumps(record))
    (out / "audit" / "a_NN.helper-2.json").unlink()
    with pytest.raises(freeze.FreezeError, match="a helper's file-read audit"):
        freeze._reconcile(out, row)


def test_the_freeze_reconciles_helper_audits_written_with_the_earlier_names(tmp_path, monkeypatch):
    """A worker's record and the audits of its process and of its helpers, written under the
    earlier names, are read as today's. They are accounted for while clean, and refused where
    one is not."""
    pytest.importorskip("numpy")
    _job(monkeypatch)
    out = (tmp_path / "job").resolve()
    record = driver._worker(ARCH, "a", "NN", str(out), [], {"helpers": 2})
    row = driver._summary(record)
    audits = sorted((out / "audit").glob("*.json"))
    assert [path.name for path in audits] == [
        "a_NN.helper-1.json",
        "a_NN.helper-2.json",
        "a_NN.json",
    ]
    for path in audits:
        written = json.loads(path.read_text())
        assert written["schema"] == "kintsugi.file-read-audit/1" and written["clean"] is True
        path.write_text(json.dumps(fakes.earlier_names("audit", written)))
        earlier = json.loads(path.read_text())
        assert earlier["schema"] == "kintsugi.library-free-audit/1" and "clean" not in earlier
        assert earlier["library_free"] is True
    stored = fakes.earlier_names("library", json.loads((out / "a" / "record_NN.json").read_text()))
    section = stored["library_free_audit"]
    assert "file_read_audit" not in stored and section["library_free"] is True
    assert [sent["audit"]["library_free"] for sent in section["helpers"]] == [True, True]
    assert not [sent for sent in section["helpers"] if "clean" in sent["audit"]]
    (out / "a" / "record_NN.json").write_text(json.dumps(stored))
    assert freeze._reconcile(out, row)["audit"] == "audit/a_NN.json"
    # The helpers' audits are read from their files again, and one that is not clean is refused.
    helper = out / "audit" / "a_NN.helper-2.json"
    clean = helper.read_text()
    helper.write_text(json.dumps(dict(json.loads(clean), library_free=False)))
    with pytest.raises(freeze.FreezeError, match="a helper's file-read audit"):
        freeze._reconcile(out, row)
    helper.write_text(clean)
    assert freeze._reconcile(out, row)["audit"] == "audit/a_NN.json"
    worker = out / "audit" / "a_NN.json"
    worker.write_text(json.dumps(dict(json.loads(worker.read_text()), library_free=False)))
    with pytest.raises(freeze.FreezeError, match="the worker's file-read audit is not clean"):
        freeze._reconcile(out, row)


@pytest.mark.parametrize("kind", ["boom", "setup", "die"])
def test_a_failing_helper_fails_its_library_and_a_dead_one_withdraws_the_job(
    tmp_path, monkeypatch, kind
):
    pytest.importorskip("numpy")
    _job(monkeypatch, fail={"NT": kind})
    result = driver.build_all(ARCH, tmp_path / "job", helpers=2, **GUARDED)
    rows = {row["layout"]: row for row in result["libraries"]}
    record = json.loads((tmp_path / "job" / "a" / "record_NT.json").read_text())
    assert record["outcome"] == "failed" and record["error"].startswith("HelperError: helper")
    assert record["file_read_audit"]["helpers_failed"]
    if kind == "die":  # a helper without an exit code of 0 and an audit, so nothing is published
        assert record["file_read_audit"]["clean"] is False
        assert result["file_read_audit"]["all_clean"] is False
        assert all(row["logic_file"] is None for row in rows.values())
        assert result["verdict"]["status"] == "failed"
    else:  # a reported error fails the library as it does without helpers; the others stand
        assert record["file_read_audit"]["clean"] is True
        assert result["file_read_audit"]["all_clean"] is True
        assert [layout for layout, row in rows.items() if row["logic_file"]] == ["NN", "TN", "TT"]
        assert result["verdict"]["status"] == "checks_failed"
        assert "library a NT: failed" in result["verdict"]["reasons"]
        assert freeze.verify(tmp_path / "job")["status"] == "verified"


@pytest.mark.parametrize("libraries", [1, 4])
def test_a_cancelled_job_stops_before_any_library_finishes(tmp_path, monkeypatch, libraries):
    pytest.importorskip("numpy")
    steps_done = _job(monkeypatch, steps=400)  # some 60 s of work per library
    if libraries == 1:
        for layout in ("NT", "TN", "TT"):
            coverage._MATRIX[ARCH][0]["layouts"][layout]["status"] = "gap"
    pools, start = [], helpers.HelperPool._start
    monkeypatch.setattr(
        helpers.HelperPool, "_start", lambda pool: pools.append(pool) or start(pool)
    )
    manager = jobs.Jobs(tmp_path / "work")

    def work(job):
        return driver.build_all(
            ARCH,
            job.directory / "out",
            helpers=1,
            progress=job.progress,
            cancelled=job.cancelled.is_set,
            **GUARDED,
        )

    job = manager.start("library", work)
    deadline = time.monotonic() + 60
    while not steps_done and time.monotonic() < deadline:
        time.sleep(0.05)
    assert steps_done and manager.cancel_all(wait=30) == []  # the job ended within the wait
    assert job.describe()["error"]["reason"] == "cancelled"
    assert {layout for layout, _ in steps_done} == {"NN"} and len(steps_done) < 400
    assert len(pools) == 1 and pools[0].report()["helpers"][0]["exit"] == 0
    assert not _alive(pools[0].report()["helpers"][0]["pid"])
    assert not list(job.directory.glob("out/a/record_N[T].json"))  # queued libraries never ran


def test_a_job_stopped_between_two_steps_ends_its_library_at_the_next_report(tmp_path, monkeypatch):
    """Without helpers nothing but the worker's own progress report sees the stop. The job is
    cancelled as soon as the first step of its first library is done; the driver reads that
    flag twice a second, so the library ends a few steps later and the others never start."""
    steps_done = _job(monkeypatch, steps=400)  # some 60 s of work per library, if never stopped
    out = tmp_path / "job"
    with pytest.raises(jobs.Cancelled, match="the job was cancelled"):
        driver.build_all(ARCH, out, cancelled=lambda: bool(steps_done), **GUARDED)
    assert {layout for layout, _ in steps_done} == {"NN"} and 0 < len(steps_done) < 400
    record = json.loads((out / "a" / "record_NN.json").read_text())
    assert (record["outcome"], record["error"]) == ("failed", "Cancelled: the job was cancelled")
    assert sorted(path.name for path in (out / "a").glob("record_*.json")) == ["record_NN.json"]


# --- the external trace ----------------------------------------------------------------------


def _traced(tmp_path, monkeypatch):
    """A frozen job of one library with two helpers, built by a traced session."""
    _job(monkeypatch)
    for layout in ("NT", "TN", "TT"):
        coverage._MATRIX[ARCH][0]["layouts"][layout]["status"] = "gap"
    session = {
        "status": "guarded",
        "violations": 0,
        "pid": os.getpid(),
        "tracer": {"status": "ok", "traced": True, "pid": 99, "comm": "strace"},
        "deny_roots": [str(tmp_path / "denied")],
        "allowed_roots": [str(tmp_path / "job")],
    }
    out = tmp_path / "job"
    result = driver.build_all(
        ARCH, out, helpers=2, deny=[str(tmp_path / "denied")], attestation=lambda: session
    )
    assert result["freeze"]["status"] == "frozen"
    record = json.loads((out / "a" / "record_NN.json").read_text())
    return out, record["file_read_audit"]["helpers"]


def _trace(out, rows, drop=()):
    """An strace -f log of that job. The server, which is also the library's worker here,
    writes the records; each helper is created by it, writes its audit and exits."""
    server = os.getpid()
    flags = "O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666"
    lines = [f'{server} execve("/usr/bin/python3", ["python3"], 0x7ffc /* 9 vars */) = 0']
    lines.append(f'{server} openat(AT_FDCWD, "{out}/a/record_NN.json", {flags}) = 5')
    for row in rows:
        pid, audit = row["pid"], row["audit"]["file"]
        if row["helper"] == 2 and "helper" in drop:
            continue
        if not (row["helper"] == 2 and "clone" in drop):
            lines.append(f"{server} clone(child_stack=NULL, flags=SIGCHLD) = {pid}")
        if not (row["helper"] == 2 and "audit" in drop):
            lines.append(f'{pid} openat(AT_FDCWD, "{audit}", {flags}) = 5')
        if not (row["helper"] == 2 and "exit" in drop):
            lines.append(f"{pid} +++ exited with 0 +++")
    lines.append(f'{server} openat(AT_FDCWD, "{out}/zero-shot-job.json", {flags}) = 5')
    target = out.parent / "trace.txt"
    target.write_text("".join(line + "\n" for line in lines))
    return str(target)


def test_attest_binds_every_helper_of_a_library_to_the_trace(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numpy")
    out, rows = _traced(tmp_path, monkeypatch)
    assert len(rows) == 2
    for drop, words in (
        ("helper", "helper 2 of a NN (pid {pid}) is not in the trace"),
        ("audit", "helper 2 of a NN (pid {pid}) is not seen writing its audit"),
        ("clone", "helper 2 of a NN (pid {pid}) does not descend from its library's worker"),
        ("exit", "the trace ends before helper 2 of a NN (pid {pid}) exits"),
    ):
        assert attest.main([_trace(out, rows, drop=(drop,)), "--job", str(out)]) == 2
        assert words.format(pid=rows[1]["pid"]) in capsys.readouterr().err
        assert not (out / attest.OUTPUT).exists()
    assert attest.main([_trace(out, rows), "--job", str(out)]) == 0
    clean = json.loads((out / attest.OUTPUT).read_text())
    assert clean["status"] == "clean" and clean["binding"]["processes"] == 3


def test_the_cli_takes_a_helper_count(tmp_path, capsys):
    with pytest.raises(SystemExit):
        driver.main(["--arch", ARCH, "--out", str(tmp_path / "job"), "--helpers", "-1"])
    assert "--helpers must not be negative" in capsys.readouterr().err
    # The command itself refuses it the same way, before it makes the job directory.
    done = subprocess.run(  # nosec B603: this interpreter, the module under test
        [sys.executable, "-m", "kintsugi.advisor.zeroshot.driver", "--arch", ARCH]
        + ["--out", str(tmp_path / "job"), "--helpers", "-1"],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path)),
    )
    assert done.returncode == 2 and "--helpers must not be negative" in done.stderr, done
    assert not (tmp_path / "job").exists()


# --- TensileLite's generator -----------------------------------------------------------------


def _mi_candidates():
    """Parameters as ``Synthesis.add`` passes them, seed genomes (TensileLite refuses some of
    them) and two repeats."""
    from kintsugi.advisor.zeroshot import synth

    seeds = synth.seed_genomes("mi")
    return [synth.mi_params(genome, [16, 16, 16, 1]) for genome in seeds[::40] + seeds[:2]]


@needs_generator
def test_helpers_derive_what_the_owner_derives_without_probing(monkeypatch):
    from tensilelite.Kintsugi import logic_loader

    problem = oracle_module.problem_type("f16->f16/f32", "NN")
    plain = oracle_module.Oracle(ARCH, problem)
    expected = view(plain.derive_many(_mi_candidates()))
    assert any(c.legal for c in plain.cache.values())
    assert any(not c.legal for c in plain.cache.values())

    shared = oracle_module.Oracle(ARCH, problem)
    local, derive = [], shared._derive
    shared._derive = lambda genome: local.append(genome) or derive(genome)
    pool = helpers.HelperPool(2)
    try:
        shared.use_helpers(pool)
        assert view(shared.derive_many(_mi_candidates())) == expected
    finally:
        report = pool.close()
    assert report["clean"] and report["failed"] is None
    assert (shared.derived, shared.codegens) == (plain.derived, plain.codegens)
    assert list(shared.cache) == list(plain.cache)
    # a helper's certificate has no Solution, and nothing derives it a second time
    remote = next(c for c in shared.cache.values() if c.legal and c.solution is None)
    with pytest.raises(ValueError, match="no Solution to assemble"):
        shared.assembles(remote)
    # the refusal derived nothing and generated no code
    assert (shared.derived, shared.codegens) == (plain.derived, plain.codegens)
    assert 0 < len(local) < shared.derived == len(shared.cache)

    # what a helper is given is enough, and its oracle never asks the assembler
    def probe(arch):
        raise AssertionError("a helper probed the assembler")

    monkeypatch.setattr(logic_loader, "_toolchain", probe)
    derive = oracle_module._helper(
        oracle_module.Oracle,
        ARCH,
        shared.requested_type,
        (shared.assembler, shared.capabilities),
        shared._isa_data,
    )
    first = next(index for index, item in enumerate(expected) if item[0])
    genome = _mi_candidates()[first]
    legal, reasons, state, digest, codegens = derive(genome)
    assert (legal, reasons, state, digest, genome) == expected[first] and codegens == 1


def _library(out, label, layout, rounds, count):
    """Build one small library under a guard, with ``count`` helpers under the same guard.

    Returns its record without times, paths, audits and solution UIDs, its logic file with the
    UIDs masked, and the UIDs, bound to the file's. The first two must not depend on ``count``.
    """
    from kintsugi.advisor.zeroshot import synth

    out.mkdir()
    active = guard.LibraryFree(allowed_roots=[out], log_path=out / "audit" / "library.json")
    pool = helpers.HelperPool(count, guard=active) if count else None
    with pool or contextlib.nullcontext(), active:
        record = synth.synthesize(
            ARCH,
            label,
            layout,
            out,
            progress=lambda _message: None,
            helpers=pool,
            generations=2,
            offspring=8,
            limits={"extra_rounds": rounds},
        )
    assert not active.violations and record["outcome"] == "built", record.get("loader_check")
    if pool is not None:
        summary = {"file": str(active.log_path), "violations": 0, "clean": True}
        audit = helpers.fold(summary, pool.report())
        assert audit["clean"] and len(audit["helpers"]) == count
        assert helpers.unaccounted(audit) is None
    # each recorded kernel owns the UID of its slot in the file, and no UID twice
    uids = [kernel.pop("solution_uid") for kernel in record["kernels"]]
    assert freeze._solution_uids(record["logic_file"]) == uids and len(set(uids)) == len(uids)
    text = Path(record["logic_file"]).read_text()
    for uid in uids:
        assert text.count(str(uid)) == 1
        text = text.replace(str(uid), "UID")
    for volatile in ("elapsed_s", "logic_file"):
        record.pop(volatile)
    # the stages, their rounds and what each derived and scored stay; what they measure goes
    record["timing"] = stage_facts(record["timing"])
    record["loader_check"].pop("sha256")  # covers the solution UIDs
    record["build_check"].pop("tail")  # the checker's progress bar prints a rate
    record = json.loads(json.dumps(record, default=str).replace(str(out), "OUT"))
    return record, text, uids


@pytest.mark.slow
@needs_generator
@needs_scorer
@pytest.mark.parametrize(
    "label, layout, mode, rounds",
    [("f16->f16/f32", "NN", "mi", 1), ("f32->f32/f32", "NT", "mac", 0)],
)
def test_a_library_is_the_same_with_helpers(tmp_path, monkeypatch, label, layout, mode, rounds):
    from kintsugi.advisor.zeroshot import synth

    full = synth.seed_genomes
    monkeypatch.setattr(synth, "seed_genomes", lambda mode: full(mode)[::48])  # a short search
    shared, shared_logic, shared_uids = _library(tmp_path / "shared", label, layout, rounds, 2)
    plain, plain_logic, plain_uids = _library(tmp_path / "plain", label, layout, rounds, 0)
    assert plain["kernel_family"]["family"] == mode and plain["generator_derivations"] > 30
    # the stage record is part of what is compared, with its stages, rounds and counters
    stages = plain["timing"]["stages"]
    assert [stage["stage"] for stage in stages][:5] == ["setup", "mode", "sizes", "seeds", "search"]
    ids = [stage["round"] for stage in stages if stage["stage"] == "round"]
    assert ids == list(range(len(plain["rounds"]))) and 1 <= len(ids) <= rounds + 1
    total = plain["timing"]["total"]
    derived = sum(stage["derivations"] for stage in stages)
    assert derived == total["derivations"] == plain["generator_derivations"]
    scored = sum(stage["scorer_calls"] for stage in stages)
    assert scored == total["scorer_calls"] == plain["origami_calls"]
    assert not {"wall_s", "cpu_s", "processes_started"} & set(stages[0])
    differ = sorted(key for key in set(plain) | set(shared) if plain.get(key) != shared.get(key))
    assert not differ
    assert shared_logic == plain_logic
    assert set(shared_uids).isdisjoint(plain_uids)  # two libraries never share a UID
