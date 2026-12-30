# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The coverage cache keeps no MX rows of a process whose library-free guard refused a read.
A probe turns the refusal into a verdict, which is no fact about the architecture.

``mx.matrix`` with stand-ins for the per-case probes (``mx.api``, ``mx.verdict``) under a
session guard, probed in this process and in a stand-in pool that runs ``mx._pooled`` here
without the session guard, as a spawned process does. The cases are TensileLite's catalog, so
the tests need the generator. CPU only.
"""

import json
from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import coverage, guard, mx

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_mx_command import ARCH, F8, FP4, PRE, REFUSED, verdict

BLOCKED = "synthesis cannot start: PermissionError"
VERDICT = mx.verdict  # the real one, since the fixture puts a stand-in in its place


@pytest.fixture
def probes(tmp_path, monkeypatch):
    """Stand-in probes, a library the session guard denies, and a cache it may write.

    The API accepts the cases of ``answers`` and refuses every other one; an accepted case is
    probed by handing out its answer. While ``library`` is in reach, the probe of a case of
    ``reads`` opens it first and, as the scoring probe does with any error, turns the guard's
    refusal into a verdict. The key of the cache is fixed.
    """
    denied = tmp_path / "denied"
    denied.mkdir()
    (denied / "library.yaml").write_text("Solutions: []\n")
    state = SimpleNamespace(
        answers={},
        probed=[],
        reads=set(),
        library=denied / "library.yaml",
        in_reach=True,
        cache=tmp_path / "cache",
        probe=None,  # the stand-in for ``mx.verdict``, for a test that wraps it
    )

    def api(arch, wanted):
        if wanted in state.answers:
            return {"status": "pass", "reason": "accepted", "source": "stand-in", "need": None}
        return {"status": "excluded", "reason": REFUSED, "source": "stand-in"}

    def probe(arch, wanted):
        state.probed.append(wanted)
        if state.in_reach and wanted in state.reads:
            try:
                open(state.library).close()
            except PermissionError:
                return verdict(wanted, "gap", "scoring", BLOCKED)
        return state.answers[wanted]

    state.probe = probe
    monkeypatch.setattr(mx, "api", api)
    monkeypatch.setattr(mx, "verdict", probe)
    monkeypatch.setattr(mx, "_MATRIX", {})
    monkeypatch.setattr(mx, "_LIBRARY", {})
    for part in ("toolchain", "generator", "source", "scorer", "profile"):
        monkeypatch.setattr(coverage, f"{part}_digest", lambda *arch: "digest")
    # set_cache_dir has no undo, and ``_pooled`` sets the device variable of its process,
    # which is this one, so all are put back after the test.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    coverage.set_cache_dir(state.cache)
    return state


def cached(probes):
    """The labels whose rows the cache holds."""
    return sorted(json.loads(path.read_text())["label"] for path in probes.cache.glob("mx-*.json"))


def listed_anew(monkeypatch):
    """No label is listed yet, as in a later process or after a listing that failed."""
    monkeypatch.setattr(mx, "_MATRIX", {})


@needs_generator
def test_rows_of_a_session_that_was_refused_a_read_are_not_cached(probes, tmp_path, monkeypatch):
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    plain = mx.plain_case(FP4, "NN")
    probes.answers.update({served: verdict(served), plain: verdict(plain)})
    probes.reads = {served}
    with fakes.session(tmp_path) as active:
        found = mx.matrix(ARCH, only=[F8, FP4], workers=1)
        # The probe turned the refused read into a verdict; the audit holds the refusal.
        assert [(row["status"], row["reason"]) for row in found[F8][0]] == [
            ("gap", f"scoring: {BLOCKED}")
        ]
        assert [refused["path"] for refused in active.violations] == [str(probes.library)]
        # No later build gets those rows, nor those of the type the session probed next.
        assert found[FP4][0] == [probes.answers[plain]] and cached(probes) == []
        # Nor what the session lists from then on, whatever its probes read.
        probes.in_reach = False
        listed_anew(monkeypatch)
        assert mx.matrix(ARCH, only=[F8, FP4], workers=1)[F8][0] == [probes.answers[served]]
        assert len(active.violations) == 1 and cached(probes) == []
    # A later build probes both types itself and keeps their rows.
    listed_anew(monkeypatch)
    with fakes.session(tmp_path) as later:
        again = mx.matrix(ARCH, only=[F8, FP4], workers=1)
    assert later.violations == []
    assert again[F8][0] == [probes.answers[served]] and again[FP4] == found[FP4]
    assert probes.probed == [served, plain] * 3 and cached(probes) == [F8, FP4]
    # And the build after it reads both from the cache.
    listed_anew(monkeypatch)
    assert mx.matrix(ARCH, only=[F8, FP4], workers=1) == again
    assert probes.probed == [served, plain] * 3


@needs_generator
def test_a_verdict_kept_from_a_refused_read_is_cached_by_no_later_listing(
    probes, tmp_path, monkeypatch
):
    """``mx`` keeps the stages of a case for the life of its process. After a listing that was
    refused a read, the next one is answered from them, without another refusal."""
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    probes.answers[served] = verdict(served)
    passed, read = {"status": "pass", "reason": ""}, []

    def stages(arch, case, api_verdict, fields, wanted):
        read.append(case)
        found = dict.fromkeys(mx.CPU_STAGES, passed)
        found["launch"] = {"status": "not_run", "reason": "a GPU stage"}
        try:
            open(probes.library).close()
        except PermissionError:  # as the scoring stage does with any error
            found["scoring"] = {"status": "blocked", "reason": BLOCKED}
        return found

    monkeypatch.setattr(mx, "verdict", VERDICT)
    monkeypatch.setattr(mx, "_probe", stages)
    with fakes.session(tmp_path) as active:
        first = mx.matrix(ARCH, only=[F8], workers=1)
        assert [(row["status"], row["reason"]) for row in first[F8][0]] == [
            ("gap", f"scoring: {BLOCKED}")
        ]
        assert len(active.violations) == 1 and cached(probes) == []
        listed_anew(monkeypatch)
        assert mx.matrix(ARCH, only=[F8], workers=1) == first
        # The kept stages answered. Nothing was read, so nothing more was refused.
        assert read == [served] and len(active.violations) == 1
        assert cached(probes) == []


@needs_generator
def test_rows_probed_under_a_guard_that_ended_meanwhile_are_not_cached(
    probes, tmp_path, monkeypatch
):
    """A server that shuts down ends its guard while a probe of one of its jobs still runs.
    The probe that was refused a read finishes with no guard active."""
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    probes.answers[served] = verdict(served)
    probes.reads = {served}
    session = guard.LibraryFree(
        denied_roots=[str(tmp_path / "denied")], allowed_roots=[str(tmp_path)]
    )
    refused = probes.probe

    def probe(arch, wanted):
        found = refused(arch, wanted)
        session.__exit__(None, None, None)
        return found

    monkeypatch.setattr(mx, "verdict", probe)
    session.__enter__()
    try:
        found = mx.matrix(ARCH, only=[F8], workers=1)
    finally:
        if guard.active() is session:
            session.__exit__(None, None, None)
    assert guard.active() is None and len(session.violations) == 1
    assert [row["status"] for row in found[F8][0]] == ["gap"] and cached(probes) == []


@needs_generator
def test_a_probe_process_caches_no_rows_of_a_read_its_guard_refused(probes, tmp_path, monkeypatch):
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    plain = mx.plain_case(FP4, "NN")
    other = next(label for label in mx.labels() if label not in (F8, FP4))
    probes.answers.update({served: verdict(served), plain: verdict(plain)})
    probes.reads = {plain}

    def pooled(*args):
        # The pool's process has no guard of its own; here it is this one, set aside.
        active = guard._STATE["guard"]
        guard._STATE["guard"] = None
        try:
            return mx._pooled(*args)
        finally:
            guard._STATE["guard"] = active

    monkeypatch.setattr(fakes.Pool, "worker", pooled)
    monkeypatch.setattr(mx, "ProcessPoolExecutor", fakes.Pool)
    with fakes.session(tmp_path) as active:
        found = mx.matrix(ARCH, only=[F8, FP4, other], workers=2)
    assert [(row["status"], row["reason"]) for row in found[FP4][0]] == [
        ("gap", f"scoring: {BLOCKED}")
    ]
    assert [refused["path"] for refused in active.violations] == [str(probes.library)]
    # The process whose guard refused the read stored nothing; the other two, each under a
    # guard of its own that refused nothing, stored theirs.
    assert found[F8][0] == [probes.answers[served]] and found[other][0] == []
    assert cached(probes) == sorted([F8, other])
    # A later build probes the type itself.
    probes.in_reach = False
    listed_anew(monkeypatch)
    with fakes.session(tmp_path) as later:
        again = mx.matrix(ARCH, only=[F8, FP4, other], workers=2)
    assert later.violations == [] and again[FP4][0] == [probes.answers[plain]]
    assert probes.probed == [served, plain, plain] and cached(probes) == sorted([F8, FP4, other])


@needs_generator
def test_an_unguarded_listing_caches_its_rows_as_before(probes, monkeypatch):
    served = mx.Case(F8, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    probes.answers[served] = verdict(served)
    probes.reads = {served}  # read, and not refused, since no guard is active
    assert guard.active() is None
    found = mx.matrix(ARCH, only=[F8], workers=1)
    assert found[F8][0] == [probes.answers[served]] and cached(probes) == [F8]
    listed_anew(monkeypatch)
    assert mx.matrix(ARCH, only=[F8], workers=1) == found and probes.probed == [served]
