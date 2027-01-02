# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Zero-shot steps the MCP performs or checks itself, through the tool surface; CPU fakes only."""

import json
import os
import re
import shutil
import stat
import threading
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, provenance
from kintsugi.mcp.server import Server, _tool_result
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
REAL_COLLECT = provenance.collect
REAL_REPORT = coverage.report
ALL = {"description": f"an Origami library of every data type for {ARCH}"}


@pytest.fixture(autouse=True)
def session_guard(tmp_path):
    """Every test runs under an active guard, as a library-free session does."""
    with fakes.session(tmp_path) as active:
        yield active


def build(server, **arguments):
    return server.handlers.call("kintsugi_build_library", dict(ALL, wait_seconds=60, **arguments))


# --- verdict ---------------------------------------------------------------------------------


def _result(**changes):
    constants = driver.search_constants()
    rows = [
        {
            "type": "a",
            "layout": "NN",
            "outcome": "built",
            "logic_file": "x.yaml",
            "selection_check_passed": True,
            "loader_check": "accepted",
            "search": constants,
        }
    ]
    result = {
        "outcome": "built",
        "libraries": rows,
        "coverage": {"passes": True, "reasons": []},
        "file_read_audit": {
            "all_clean": True,
            "session": {"status": "guarded", "violations": 0},
        },
        "required_settings": {"unmet": []},
        "provenance": fakes.complete_provenance(),
    }
    for key, value in changes.items():
        if key == "job_outcome":
            result["outcome"] = value
        elif key in rows[0]:
            rows[0][key] = value
        else:
            result[key] = value
    return result


def _session(all_library_free=True, **session):
    return {"file_read_audit": {"all_clean": all_library_free, "session": session}}


@pytest.mark.parametrize(
    "change, words",
    [
        (
            {"coverage": {"passes": False, "reasons": ["gap: b NN"]}},
            "problem-type coverage: gap: b NN",
        ),
        (
            {"file_read_audit": {"all_clean": False}},
            "file-read audit: missing or failed for the build of a library",
        ),
        # A failed worker audit alone, under a clean session audit.
        (
            _session(status="guarded", violations=0, all_library_free=False),
            "file-read audit: missing or failed for the build of a library",
        ),
        (
            {"file_read_audit": {"all_clean": True}},
            "file-read audit: the session has none (not recorded)",
        ),
        (
            _session(status="no session guard", violations=None),
            "file-read audit: the session has none (no session guard)",
        ),
        (
            _session(status="guarded", violations=None),
            "file-read audit: the session's audit records no violation count",
        ),
        (
            _session(status="guarded", violations=2),
            "file-read audit: the session's audit recorded 2 violations",
        ),
        ({"job_outcome": "failed"}, "job outcome: failed"),
        ({"job_outcome": None}, "job outcome: not recorded"),
        ({"selection_check_passed": False}, "selection check a NN"),
        ({"selection_check_passed": None}, "selection check a NN"),
        ({"loader_check": "unchecked"}, "loader check a NN: unchecked"),
        ({"outcome": "written_not_loaded"}, "library a NN: written_not_loaded"),
        ({"search": {"seed": 1}}, "search settings a NN"),
        (
            {"required_settings": {"unmet": [{"type": "a"}]}},
            "required settings: 1 libraries do not meet them",
        ),
    ],
)
def test_each_failing_input_makes_the_verdict_incomplete(change, words):
    assert driver.verdict(_result())["status"] == "checks_passed"
    found = driver.verdict(_result(**change))
    assert found["status"] == "checks_failed"
    assert any(words in reason for reason in found["reasons"]), found


def test_a_failed_worker_audit_is_its_own_reason():
    failed = _session(status="guarded", violations=0, all_library_free=False)
    assert driver.verdict(_result(**failed)) == {
        "status": "checks_failed",
        "reasons": ["file-read audit: missing or failed for the build of a library"],
    }


def test_no_file_is_failed_and_a_recorded_verdict_is_ignored():
    assert driver.verdict(_result(logic_file=None))["status"] == "failed"
    forged = _result(
        coverage={"passes": False, "reasons": ["gap"]}, verdict={"status": "checks_passed"}
    )
    assert driver.verdict(forged)["status"] == "checks_failed"


def test_a_partial_job_is_incomplete_through_the_mcp(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=("a", "b"), gate_passes=False)
    server = fakes.server(tmp_path)
    job = build(server)
    assert job["state"] == "checks_failed", job
    assert job["result"]["verdict"]["status"] == "checks_failed"
    assert job["error"]["reason"] == "checks_failed"
    wrapped = _tool_result(job)
    assert wrapped["content"][0]["text"].startswith(
        "CHECKS FAILED: job outcome: partial; problem-type coverage: gap: b NN"
    )
    assert not wrapped["isError"]
    assert json.loads(wrapped["content"][1]["text"])["state"] == "checks_failed"
    persisted = fakes.load(job["persisted"]["file"])
    assert persisted["state"] == "checks_failed"
    # The server's own reply for the job has the verdict line first, and no tool error, which
    # only a failed job is.
    served = server.call_tool({"name": "kintsugi_job", "arguments": {"job_id": job["job_id"]}})
    assert served["isError"] is False
    assert served["content"][0]["text"] == wrapped["content"][0]["text"]
    assert served["structuredContent"]["state"] == "checks_failed"


def test_a_job_whose_certificates_all_fail_is_not_succeeded(tmp_path, monkeypatch):
    fakes.install(
        monkeypatch,
        overrides={
            ("a", layout): {"selection_check": {"passes": False}} for layout in fakes.LAYOUTS
        },
    )
    job = build(fakes.server(tmp_path))
    assert job["result"]["outcome"] == "built"  # outcome keeps its meaning
    assert job["state"] == "checks_failed"
    assert len(job["result"]["verdict"]["reasons"]) == len(fakes.LAYOUTS)


def _run(tmp_path, result):
    from kintsugi.advisor.jobs import Jobs

    return Jobs(tmp_path / "jobs").start("library", lambda _job: result, wait=10)


def test_a_forged_verdict_is_recomputed_by_the_job_runner(tmp_path, monkeypatch):
    forged = dict(
        _result(coverage={"passes": False, "reasons": ["gap"]}),
        source="zero-shot",
        schema=driver.SCHEMA,
        verdict={"status": "checks_passed", "reasons": []},
    )
    # Without a freeze the job is failed, whatever verdict it carries.
    job = _run(tmp_path, forged)
    assert job.state == "failed" and job.result["verdict"]["status"] == "failed"
    assert job.result["verdict"]["reasons"] == ["freeze: the job was not frozen"]
    # A frozen job with a coverage gap, published under a forged complete verdict.
    fakes.install(monkeypatch, labels=("a", "b"), gate_passes=False)
    built = build(fakes.server(tmp_path))["result"]
    assert built["freeze"]["status"] == "frozen" and built["verdict"]["status"] == "checks_failed"
    job = _run(tmp_path, dict(built, verdict={"status": "checks_passed", "reasons": []}))
    assert job.state == "checks_failed" and job.result["verdict"]["status"] == "checks_failed"
    assert job.result["verdict"]["reasons"] == built["verdict"]["reasons"]
    assert "problem-type coverage: gap: b NN: fake" in job.result["verdict"]["reasons"]


def test_the_job_runner_needs_the_outcome_the_session_audit_and_the_freeze(tmp_path, monkeypatch):
    # Rows that pass are not enough without an accepted outcome, a session audit and a freeze.
    bare = dict(_result(job_outcome="failed"), source="zero-shot", schema=driver.SCHEMA)
    bare["file_read_audit"] = {"all_clean": True}
    job = _run(tmp_path, bare)
    assert job.state == "failed" and "not frozen" in job.error["message"]
    unfrozen = dict(_result(), source="zero-shot", schema=driver.SCHEMA)
    assert driver.verdict(unfrozen)["status"] == "checks_passed"  # the sealed verdict alone
    assert _run(tmp_path, unfrozen).state == "failed"
    # A real job, published under another digest than the one its freeze has on disk.
    fakes.install(monkeypatch)
    built = build(fakes.server(tmp_path))["result"]
    assert _run(tmp_path, dict(built)).state == "succeeded"
    forged = dict(built, freeze=dict(built["freeze"], digest="0" * 64))
    job = _run(tmp_path, forged)
    assert job.state == "failed"
    assert "freeze: its digest is not the one this build issued" in job.error["message"]


def test_normal_mode_jobs_keep_succeeded(tmp_path):
    from kintsugi.advisor.jobs import Jobs

    job = Jobs(tmp_path).start("library", lambda _job: {"outcome": "partial"}, wait=10)
    assert job.state == "succeeded"
    assert (
        "content" in _tool_result(job.describe())
        and len(_tool_result(job.describe())["content"]) == 1
    )


def test_type_coverage_accepts_an_incomplete_job(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=("a", "b"), gate_passes=False)
    server = fakes.server(tmp_path)
    job = build(server)
    gate = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    assert gate["kind"] == "gate" and not gate["passes"]


def test_the_coverage_check_of_a_job_takes_the_settings_the_job_recorded(tmp_path, monkeypatch):
    """Under the section's current name, or under the name and the keys an earlier build
    recorded them with. This reads a record, whatever names a call may use."""
    from kintsugi.mcp.tools import _recorded_settings

    today = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["UseBias"], "unmet": []}
    earlier = {"in_process": {"StreamK": 3}, "post_selection": ["UseBias"], "unmet": []}
    assert _recorded_settings({"required_settings": today}) == today
    assert _recorded_settings({"always_on": earlier}) == earlier
    only = {"in_process": {"StreamK": 3}}
    assert _recorded_settings({"always_on": only}) == only
    # With no section, or an empty one, the job recorded no settings.
    assert _recorded_settings({}) is None
    assert _recorded_settings({"required_settings": {}}) is None
    # The tool gives the gate what the job's record holds.
    fakes.install(monkeypatch)
    server = fakes.server(tmp_path)
    job = build(server)
    gate, seen = coverage.report, []

    def report(arch, **given):
        seen.append(given["always_on"])
        return gate(arch, **given)

    monkeypatch.setattr(coverage, "report", report)
    check = {"job_id": job["job_id"]}
    result = server.jobs.get(job["job_id"]).result
    recorded = result["required_settings"]
    assert recorded and {"kernel_parameters", "epilogue"} <= set(recorded)
    assert server.handlers.call("kintsugi_problem_type_support", check)["kind"] == "gate"
    assert seen == [recorded]
    del result["required_settings"]
    result["always_on"] = earlier  # as an earlier build recorded the section
    assert server.handlers.call("kintsugi_problem_type_support", check)["kind"] == "gate"
    assert seen == [recorded, earlier]


# --- reject what the build ignores -----------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"description": f"every data type for {ARCH} at 90% of peak"},
        {"description": f"every data type for {ARCH}, done in 2 hours"},
        {"description": f"every data type for {ARCH} with the roofline model"},
        {"description": f"every data type for {ARCH} on 32 CUs"},
        {"description": f"every data type for {ARCH} with relu"},
        {"backend": "roofline"},
        {"efficiency_reference": "best_kernel"},
        {"hardware": {"compute_units": 32}},
        {"compute_units": 32},
        {"bias": True},
        {"aux": True},
        {"gradient": True},
        {"scale_alpha_vector": True},
        {"target_efficiency": 0.9},
        {"time_budget_s": 60},
        {"max_kernels": 4},
        {"problems": ["64x64x64"]},
    ],
)
def test_a_stated_field_the_build_ignores_is_a_question(tmp_path, monkeypatch, arguments):
    fakes.install(monkeypatch)
    server = Server(tmp_path, library_free=True)
    calls = []
    monkeypatch.setattr(server.jobs, "start", lambda *a, **k: calls.append(a))
    result = server.handlers.call("kintsugi_build_library", dict(ALL, **arguments))
    assert result["needs_input"] and not calls
    assert "request" not in result and result["effective_request"]["source"] == "zero-shot"
    from kintsugi.mcp.tools import TOOL_SCHEMAS

    # Every row is a field the parse tool takes too, so the parse below is checked for each.
    assert set(arguments) <= set(TOOL_SCHEMAS["kintsugi_parse_request"]["properties"])
    parsed = server.handlers.call("kintsugi_parse_request", dict(ALL, mode="library", **arguments))
    assert not parsed["ready"]


def test_the_former_name_of_a_field_the_build_ignores_is_refused(tmp_path, monkeypatch):
    """``basis`` is no field of either tool, unlike ``efficiency_reference``, which the build
    asks about (a row above). The call is refused, not asked about, and no job starts."""
    from kintsugi.mcp.tools import TOOL_SCHEMAS

    fakes.install(monkeypatch)
    server = Server(tmp_path, library_free=True)
    calls = []
    monkeypatch.setattr(server.jobs, "start", lambda *a, **k: calls.append(a))
    arguments = {"basis": "pool"}
    for tool, asked in (
        ("kintsugi_build_library", dict(ALL, **arguments)),
        ("kintsugi_parse_request", dict(ALL, mode="library", **arguments)),
    ):
        assert not set(arguments) & set(TOOL_SCHEMAS[tool]["properties"]), tool
        with pytest.raises(InvalidArguments) as refused:
            server.handlers.call(tool, asked)
        assert str(refused.value) == "arguments.basis is not a known field", tool
    assert not calls and server.jobs.jobs == {}


def test_a_layout_is_required_and_no_defaults_are_echoed(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=("a", "b"))
    monkeypatch.setattr(coverage, "fields", lambda label: {})  # not in the typed-GEMM table
    coverage.matrix(ARCH)[0]["layouts"] = {"NN": {"status": "served"}}
    coverage.matrix(ARCH)[1]["layouts"]["NN"]["status"] = "excluded"
    server = Server(tmp_path, library_free=True)
    arguments = {"description": f"an Origami library of every data type for {ARCH}, NN layout"}
    parsed = server.handlers.call("kintsugi_parse_request", dict(arguments, mode="library"))
    assert parsed["ready"], parsed["questions"]
    effective = parsed["effective_request"]
    assert effective["constraints"]["trans_a"] is False
    assert effective["constraints"]["trans_b"] is False
    assert effective["limits"] == driver.search_constants()["limits"]
    job = server.handlers.call("kintsugi_build_library", dict(arguments, wait_seconds=60))
    result = job["result"]
    assert result["scope"]["constraints"] == effective["constraints"]
    assert {(r["type"], r["layout"]) for r in result["libraries"]} == {("a", "NN")}
    assert result["effective_request"]["types"] == ["a"]
    for key in (
        "request",
        "target_efficiency",
        "efficiency_reference",
        "basis",
        "time_budget_s",
        "pool",
    ):
        assert key not in result and key not in result["effective_request"]
    assert not any("600 seconds" in note for note in result["assumptions"])


def test_normal_mode_still_takes_a_percentage(tmp_path):
    server = Server(tmp_path)
    parsed = server.handlers.call(
        "kintsugi_parse_request",
        {"description": "bf16 NN library on gfx942 at 90% of the best kernel within 2 minutes"},
    )
    assert parsed["target_efficiency"] == 0.9 and parsed["time_budget_s"] == 120
    assert "target_efficiency" in parsed["stated"]


# --- scorer capability -----------------------------------------------------------------------


def test_capabilities_probe_every_modelled_arch_without_a_default(tmp_path, monkeypatch):
    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import scoring

    seen = []
    named = ["gfx942", "gfxA", "gfxB"]  # what the scorer says Origami names

    def probe(executable=None, *, arch):
        seen.append(arch)
        return fakes.probe(arch != "gfx942")(executable, arch=arch)

    monkeypatch.setattr(scoring, "probe_native", probe)
    monkeypatch.setattr(scoring, "architectures", lambda executable=None: list(named))
    server = Server(tmp_path, library_free=True)
    every = server.handlers.call("kintsugi_capabilities", {})["modes"]["library"]
    assert sorted(every["origami_ranking"]) == sorted(named) == sorted(seen)
    assert not hasattr(models, "ORIGAMI_HARDWARE")  # no list of architectures in Python
    seen.clear()
    one = server.handlers.call("kintsugi_capabilities", {"arch": "gfx942"})["modes"]["library"]
    assert seen == ["gfx942"] and not one["available"]
    assert one["origami_ranking"]["gfx942"]["device_profile"]["status"] == "unknown"


def test_an_unavailable_scorer_stops_the_build(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import scoring

    fakes.install(monkeypatch)
    monkeypatch.setattr(scoring, "probe_native", fakes.probe(False))
    server = Server(tmp_path, library_free=True)
    calls = []
    monkeypatch.setattr(server.jobs, "start", lambda *a, **k: calls.append(a))
    result = server.handlers.call("kintsugi_build_library", ALL)
    assert "scorer" in result["needs_input"][0] and not calls


def test_a_module_without_the_profile_field_reports_unknown():
    from kintsugi.advisor.zeroshot import scoring

    class Module:
        pass

    class Reporting:
        @staticmethod
        def runtime_profile_source(arch):
            return "exact"

    assert scoring.runtime_profile(Module(), "gfxX")["status"] == "unknown"
    assert scoring.runtime_profile(Reporting(), "gfxX") == {
        "status": "matches_runtime",
        "source": "exact",
    }


# --- provenance ------------------------------------------------------------------------------


def test_the_job_records_complete_provenance_with_fixed_limits(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import coverage

    fakes.install(monkeypatch)
    monkeypatch.setattr(provenance, "collect", REAL_COLLECT)
    monkeypatch.setattr(coverage, "toolchain_digest", lambda arch: "4" * 64)
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: {"OCP"})
    job = build(Server(tmp_path, library_free=True))
    record = job["result"]["provenance"]
    for key in ("git", "sources", "scorer", "toolchain", "search", "required_settings", "server"):
        assert key in record, key
    limits = dict(record["limits"])
    assert limits.pop("overridable") is False
    assert limits == driver.search_constants()["limits"]
    assert record["search"]["seed"] == driver.search_constants()["seed"]
    assert record["toolchain"] == {"status": "ok", "sha256": "4" * 64, "fp8_encodings": ["OCP"]}
    assert record["sources"]["status"] == "ok"
    # The fake scorer module is not on disk, so it is unavailable and the job is incomplete.
    assert record["scorer"]["status"] == "unavailable"
    assert job["state"] == "checks_failed"
    assert any(r.startswith("provenance scorer") for r in job["result"]["verdict"]["reasons"])


def test_targets_cannot_be_passed():
    with pytest.raises(InvalidArguments, match="targets"):
        Server("/nonexistent").handlers.call(
            "kintsugi_build_library", dict(ALL, targets={"worst": 0.5})
        )


def test_git_missing_is_unavailable_and_incomplete(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    state = provenance.git_state()
    assert state["status"] == "unavailable"
    assert driver.verdict(_result(provenance=dict(fakes.complete_provenance(), git=state))) == {
        "status": "checks_failed",
        "reasons": ["provenance git: git is not on PATH"],
    }


def test_git_state_is_pathspec_limited_and_sees_a_dirty_file(tmp_path, monkeypatch):
    import subprocess

    package = tmp_path / "repo" / "pkg"
    package.mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    (tmp_path / "repo" / "Logic").mkdir()
    git = ["git", "-C", str(tmp_path / "repo")]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True
    )
    clean = provenance.git_state(package)
    assert clean["status"] == "ok" and not clean["dirty"] and clean["pathspec"] == ["pkg"]
    (package / "a.py").write_text("x = 2\n")
    calls = []
    run = subprocess.run

    def spy(argv, **kwargs):
        calls.append(argv)
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    assert provenance.git_state(package)["dirty"] is True
    status = next(argv for argv in calls if "status" in argv)
    assert status[status.index("--") + 1 :] == ["pkg"]
    assert not any("Logic" in part for argv in calls for part in argv)


# --- freeze ----------------------------------------------------------------------------------


def _frozen_job(tmp_path, monkeypatch, **install):
    fakes.install(monkeypatch, **install)
    server = fakes.server(tmp_path)
    job = build(server)
    return server, job, Path(job["result"]["out_dir"])


def test_every_build_is_frozen_and_verifies(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import freeze

    server, job, out = _frozen_job(tmp_path, monkeypatch)
    assert job["result"]["freeze"]["status"] == "frozen" and job["state"] == "succeeded"
    check = server.handlers.call("kintsugi_freeze_check", {"job_id": job["job_id"]})
    assert check["status"] == "verified" and check["libraries"] == len(fakes.LAYOUTS)
    assert (out / "FROZEN").read_text().strip() == freeze._sha(out / "freeze.json")
    document = json.loads((out / "freeze.json").read_text())
    assert document["verdict"]["status"] == "checks_passed" and document["provenance"]
    for line in (out / "libraries.sha256").read_text().splitlines():
        sha, name = line.split("  ")
        assert freeze._sha(out / name) == sha and not freeze._writable(out / name)
    assert check["read_only"]["writable"] == []
    assert freeze.main(["verify", str(out)]) == 0
    # The freeze lists each library with the kernels its worker recorded and its file holds.
    assert [item["solution_uids"] for item in check["published"]] == [
        [fakes.uid("a", layout, index) for index in range(2)] for layout in fakes.LAYOUTS
    ]


def _writable(path):
    for item in (path.parent, path):
        if item.exists():
            item.chmod(item.stat().st_mode | stat.S_IWUSR)


@pytest.mark.parametrize("tamper", ["edit", "append", "delete", "add"])
def test_a_tampered_library_fails_verification(tmp_path, monkeypatch, tamper):
    server, job, out = _frozen_job(tmp_path, monkeypatch)
    name = (out / "libraries.sha256").read_text().splitlines()[0].split("  ")[1]
    target = out / name
    _writable(target)
    if tamper == "edit":
        target.write_text(target.read_text().replace("Solutions", "Solution"))
    elif tamper == "append":
        target.write_text(target.read_text() + "# more\n")
    elif tamper == "delete":
        target.unlink()
    else:
        target = target.parent / "extra.yaml"
        target.write_text("x: 1\n")
        name = target.relative_to(out).as_posix()
    check = server.handlers.call("kintsugi_freeze_check", {"job_id": job["job_id"]})
    assert check["status"] == "mismatch" and name in check["detail"], check


def test_a_tampered_freeze_record_fails(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import freeze

    _, _, out = _frozen_job(tmp_path, monkeypatch)
    _writable(out / "freeze.json")
    document = json.loads((out / "freeze.json").read_text())
    document["verdict"] = {"status": "checks_passed", "reasons": ["edited"]}
    (out / "freeze.json").write_text(json.dumps(document))
    assert "does not match FROZEN" in freeze.verify(out)["detail"]
    assert freeze.main(["verify", str(out)]) == 1


def _refused_freeze(tmp_path, monkeypatch, after=None, **install):
    """Build with a worker whose artifacts ``after`` changes once the record is written."""
    fakes.install(monkeypatch, **install)
    if after is not None:
        plain = fakes.Pool.worker

        def changed(arch, label, layout, out_dir, *rest):
            record = plain(arch, label, layout, out_dir, *rest)
            after(Path(out_dir), label, layout, record)
            return record

        fakes.Pool.worker = changed
    job = build(fakes.server(tmp_path))
    assert job["state"] == "failed" and job["result"]["freeze"]["status"] == "refused"
    assert not (Path(job["result"]["out_dir"]) / "FROZEN").exists()
    return job["result"]["verdict"]["reasons"][0]


def test_an_unlisted_logic_file_refuses_the_freeze(tmp_path, monkeypatch):
    def stray(out_dir, *_):
        (out_dir / "stray.yaml").write_text("x: 1\n")

    assert "stray.yaml" in _refused_freeze(tmp_path, monkeypatch, stray)


def test_the_freeze_refuses_bytes_the_worker_did_not_validate(tmp_path, monkeypatch):
    def append(out_dir, label, layout, record):
        if layout == "NT":  # after the worker recorded the publication hash
            with open(record["logic_file"], "a") as handle:
                handle.write("# appended while other workers ran\n")

    reason = _refused_freeze(tmp_path, monkeypatch, append)
    assert "a NT" in reason and "not the ones the worker validated" in reason


@pytest.mark.parametrize(
    "override, words",
    [
        ({"kernels": []}, "lists no kernels"),
        ({"kernels": [{"solution_uid": 7}, {"solution_uid": 7}]}, "distinct solution UIDs"),
        (
            {"kernels": [{"solution_uid": "0uaTN0"}, {"solution_uid": None}]},
            "distinct solution UIDs",
        ),
        ({"kernel_count": 8}, "kernel counts"),
        ({"kernels": [{"solution_uid": 7}, {"solution_uid": 8}]}, "not the worker record's"),
        ({"type": "b"}, "another library"),
    ],
)
def test_the_freeze_refuses_a_record_that_is_not_the_files(tmp_path, monkeypatch, override, words):
    def rewrite(out_dir, label, layout, record):
        if layout == "TN":  # the row the job keeps still says two kernels of type a
            path = Path(record["logic_file"]).parent / "record_TN.json"
            path.write_text(json.dumps(dict(record, **override)))

    reason = _refused_freeze(tmp_path, monkeypatch, rewrite)
    assert "a TN" in reason and words in reason


@pytest.mark.parametrize("missing", ["record", "audit"])
def test_the_freeze_needs_every_worker_record_and_audit(tmp_path, monkeypatch, missing):
    def remove(out_dir, label, layout, record):
        if layout == "TT" and missing == "record":
            (Path(record["logic_file"]).parent / "record_TT.json").unlink()
        elif layout == "TT":
            Path(record["file_read_audit"]["file"]).write_text('{"clean": false}')

    reason = _refused_freeze(tmp_path, monkeypatch, remove)
    assert "a TT" in reason and ("unreadable record" in reason or "audit is not clean" in reason)
    # Each of the two has its own reason.
    assert {"record": "unreadable record", "audit": "audit is not clean"}[missing] in reason


def test_a_frozen_dir_is_not_frozen_again_and_unfrozen_dirs_say_so(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import freeze

    _, job, out = _frozen_job(tmp_path, monkeypatch)
    with pytest.raises(freeze.FreezeError, match="already frozen"):
        freeze.freeze(out, job["result"])
    assert freeze.verify(tmp_path)["status"] == "not frozen"


def test_an_incomplete_job_is_frozen_with_its_verdict(tmp_path, monkeypatch):
    _, job, out = _frozen_job(tmp_path, monkeypatch, labels=("a", "b"), gate_passes=False)
    assert job["state"] == "checks_failed" and job["result"]["freeze"]["status"] == "frozen"
    assert json.loads((out / "freeze.json").read_text())["verdict"]["status"] == "checks_failed"


def test_python_callers_cannot_change_the_limits_and_the_record_holds_what_ran(
    tmp_path, monkeypatch
):
    from kintsugi.advisor.zeroshot import challenge

    fakes.install(monkeypatch)
    for options in ({"limits": {"worst_loss": 1}}, {"taken_uids": [1]}, {"seed": "x"}):
        with pytest.raises(ValueError, match="cannot be set|must be"):
            driver.build_all(ARCH, tmp_path / "refused", options=options)
    result = driver.build_all(
        ARCH,
        tmp_path / "seeded",
        options={"seed": 123},
        attestation=lambda: {"status": "guarded", "violations": 0},
    )
    assert result["verdict"]["status"] == "checks_passed", result["verdict"]
    assert result["provenance"]["search"]["seed"] == 123
    assert all(row["search"]["seed"] == 123 for row in result["libraries"])
    assert result["provenance"]["limits"]["worst_loss"] == 0.05
    # The challenge set excludes the sizes the workers recorded, whatever seed drew them.
    drawn = challenge.draw(tmp_path / "seeded", draws=8, per_stratum=1)
    fresh = {challenge.shape_module.key(s) for s in drawn["sizes"] if s["sample"] == "fresh"}
    assert fresh and not fresh & _recorded_sizes(tmp_path / "seeded")
    # No sample, the known failing sizes included, is a size of the splits or one fed back.
    every = {challenge.shape_module.key(s) for s in drawn["sizes"]}
    assert fresh < every and not every & _split_and_feedback_sizes(tmp_path / "seeded")
    # A worker that ran other settings than the record's makes the job incomplete.
    fakes.install(monkeypatch, overrides={("a", "NN"): {"search": {"seed": 1}}})
    job = build(fakes.server(tmp_path))
    assert (
        "search settings a NN: not the ones the job records" in job["result"]["verdict"]["reasons"]
    )


def test_provenance_needs_its_values_not_only_a_status():
    complete = fakes.complete_provenance()
    assert provenance.missing(complete) == []
    for key in provenance.REQUIRED:
        assert provenance.missing(dict(complete, **{key: {"status": "ok"}})) == [
            f"provenance {key}: recorded without its values"
        ]
    assert provenance.missing(dict(complete, limits={"overridable": False}))
    assert provenance.missing(dict(complete, search={}))


# --- library-free attestation in the record --------------------------------------------------


def test_the_job_records_the_session_and_a_missing_audit_or_violation_is_incomplete(
    tmp_path, monkeypatch, session_guard
):
    from kintsugi.advisor.zeroshot import attest, guard

    fakes.install(monkeypatch)
    job = build(Server(tmp_path, library_free=True))
    session = job["result"]["file_read_audit"]["session"]
    assert session["status"] == "no session guard" and "device_masks" in session
    assert session["external_trace"]["status"] in ("pending", "not traced")
    assert job["state"] == "checks_failed"
    assert (
        "file-read audit: the session has none (no session guard)"
        in job["result"]["verdict"]["reasons"][0]
    )
    idle = Server(tmp_path, library_free=True)
    idle.session_guard = guard.LibraryFree()  # a guard that is not the one checking the process
    job = build(idle)
    assert job["result"]["file_read_audit"]["session"]["status"] == "session guard not active"
    assert job["state"] == "checks_failed"
    server = fakes.server(tmp_path)
    job = build(server)
    session = job["result"]["file_read_audit"]["session"]
    assert session["status"] == "guarded" and session["violations"] == 0
    assert session["pid"] == os.getpid() and str(tmp_path) in session["allowed_roots"]
    assert str(tmp_path / "denied") in session["deny_roots"] and job["state"] == "succeeded"
    session_guard.violations.append({"path": "x"})
    job = build(server)
    session = job["result"]["file_read_audit"]["session"]
    assert session["status"] == "guarded" and session["violations"] == 1
    assert str(tmp_path / "denied") in session["deny_roots"]
    assert job["state"] == "checks_failed"
    assert (
        "file-read audit: the session's audit recorded 1 violations"
        in job["result"]["verdict"]["reasons"][0]
    )
    # Which of its two values the trace status has is the recorded tracer's. Under one, the
    # trace is pending its review.
    tracer = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: tracer)
    session = build(server)["result"]["file_read_audit"]["session"]
    assert session["tracer"] == tracer and session["external_trace"]["status"] == "pending"


def test_tracer_detection_reads_tracer_pid(tmp_path):
    from kintsugi.advisor.zeroshot import attest

    status = tmp_path / "status"
    status.write_text("Name:\tpython\nTracerPid:\t0\n")
    assert attest.tracer(status) == {"status": "ok", "traced": False, "pid": None, "comm": None}
    status.write_text(f"Name:\tpython\nTracerPid:\t{os.getpid()}\n")
    traced = attest.tracer(status)
    assert traced["traced"] and traced["pid"] == os.getpid() and traced["comm"]
    assert attest.session(None, status_path=status)["external_trace"]["status"] == "pending"
    assert attest.tracer(tmp_path / "missing")["status"] == "unavailable"


def test_a_library_free_server_needs_every_device_mask(monkeypatch, capsys):
    from kintsugi.mcp import server as server_module

    no_option = "unrecognized arguments: --library-free"
    unmasked = "ROCR_VISIBLE_DEVICES must be -1"
    for mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(mask, "-1")
    assert server_module.arguments(["--no-existing-logic"]).require_masks is True
    with pytest.raises(SystemExit):
        server_module.arguments(["--library-free"])
    assert no_option in capsys.readouterr().err
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        server_module.arguments(["--no-existing-logic"])
    assert unmasked in capsys.readouterr().err
    with pytest.raises(SystemExit):  # with a device unmasked too, and refused for its name
        server_module.arguments(["--library-free"])
    said = capsys.readouterr().err
    assert no_option in said and unmasked not in said
    relaxed = server_module.arguments(["--no-existing-logic", "--no-require-masks"])
    assert relaxed.require_masks is False
    assert server_module.arguments([]).require_masks is False


# --- challenge sizes -------------------------------------------------------------------------


def _recorded_sizes(out):
    """Every size the job's worker records say a search gave its scorer."""
    from kintsugi.advisor.zeroshot import challenge, shapes

    records = [json.loads(path.read_text()) for path in Path(out).glob("*/record_*.json")]
    return {shapes.key(s) for record in records for s in challenge.synthesis_sizes(record)}


def _split_and_feedback_sizes(out):
    """Every size of the splits the job's workers recorded, and every size they fed back."""
    from kintsugi.advisor.zeroshot import shapes

    found = set()
    records = [json.loads(path.read_text()) for path in Path(out).glob("*/record_*.json")]
    assert records
    for record in records:
        splits = record["sizes"]["splits"]
        assert set(splits) == {"train", "unseen", "routing", "final_test"}
        found.update(tuple(size) for rows in splits.values() for size in rows)
        found.update(shapes.key(s) for step in record["rounds"] for s in step["feedback_sizes"])
    return found


def _challenge(server, job, **arguments):
    arguments = dict({"draws": 8, "per_stratum": 1}, **arguments)
    return server.handlers.call(
        "kintsugi_evaluation_sizes", dict(job_id=job["job_id"], **arguments)
    )


def test_challenge_sizes_are_sealed_by_the_freeze(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge, shapes

    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=("a", "b"))
    first = _challenge(server, job)
    assert first["status"] == "drawn"
    manifest = first["manifest"]
    check = server.handlers.call("kintsugi_freeze_check", {"job_id": job["job_id"]})
    assert manifest["freeze_digest"] == check["digest"]
    assert manifest["seed"] == challenge.seed(ARCH, check["list_digest"])
    assert set(manifest["pairs"]) == {f"{t} {l}" for t in ("a", "b") for l in fakes.LAYOUTS}
    again = _challenge(server, job)
    assert again["status"] == "existing" and again["manifest"] == manifest
    sizes = json.loads((out / "evaluation/challenge/sizes.json").read_text())
    fresh = [s for s in sizes if s["sample"] == "fresh"]
    assert not _recorded_sizes(out) & {shapes.key(s) for s in fresh}
    # No sample, the known failing sizes included, is a size of the splits or one fed back.
    assert len(fresh) < len(sizes)
    assert not _split_and_feedback_sizes(out) & {shapes.key(s) for s in sizes}
    assert sum(sum(pair.values()) for pair in manifest["pairs"].values()) == len(sizes)
    assert manifest["sizes"] == len(sizes) and any(s["batch"] > 1 for s in fresh)
    with pytest.raises(InvalidArguments, match="never redrawn"):
        _challenge(server, job, max_mnk=10)


def test_the_exclusion_uses_the_recorded_splits_and_feedback(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import shapes, synth

    record = fakes.shape_record(ARCH)
    seed = driver.search_constants()["seed"]
    splits = synth.split_sizes(seed, record["selection_check"]["domain"])
    keys = [{shapes.key(s) for s in split} for split in splits.values()]
    assert sum(map(len, keys)) == len(set().union(*keys))  # the splits are disjoint
    server, job, out = _frozen_job(tmp_path, monkeypatch)
    manifest = _challenge(server, job)["manifest"]
    sizes = json.loads((out / "evaluation/challenge/sizes.json").read_text())
    recorded = _recorded_sizes(out)
    assert {tuple(size) for rows in record["sizes"]["splits"].values() for size in rows} < recorded
    hole, fed = (shapes.key(s) for s in (fakes.HOLE, fakes.FEEDBACK))
    samples = {}
    for size in sizes:
        samples.setdefault(shapes.key(size), set()).add(size["sample"])
    # The hole the last round fed back is training data, neither a draw nor a known failing
    # size.
    assert fed in recorded and fed not in samples and samples[hole] == {"known_failing"}
    assert not recorded & {key for key, found in samples.items() if "fresh" in found}
    assert manifest["samples"] == {"fresh": len(sizes) - 4, "known_failing": 4}
    assert all(pair["fresh"] > 0 for pair in manifest["pairs"].values())


def test_caps_that_empty_a_library_refuse_the_draw_and_zero_strata_is_kept(tmp_path, monkeypatch):
    server, job, out = _frozen_job(tmp_path, monkeypatch)
    # The draws are made inside the caps, so only caps that hold no GEMM empty a library.
    with pytest.raises(InvalidArguments, match="no fresh case for a NN"):
        _challenge(server, job, max_elements=2)
    assert not (out / "evaluation/challenge").exists()  # nothing was sealed
    drawn = _challenge(server, job, per_stratum=0)
    assert drawn["manifest"]["parameters"]["per_stratum"] == 0
    sizes = json.loads((out / "evaluation/challenge/sizes.json").read_text())
    assert {s["stratum"] for s in sizes} == {"challenge", "known_failing"}


def test_two_draws_at_once_publish_one_set(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge

    _, _, out = _frozen_job(tmp_path, monkeypatch)
    stored, both = challenge._stored, threading.Barrier(2, timeout=30)
    seen = threading.local()

    def unseen_once(directory):
        if getattr(seen, "done", False):
            return stored(directory)
        seen.done = True
        both.wait()  # both calls are past the existence check before either publishes
        return None

    monkeypatch.setattr(challenge, "_stored", unseen_once)
    found = []
    threads = [
        threading.Thread(target=lambda: found.append(challenge.draw(out, draws=8, per_stratum=1)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(result["status"] for result in found) == ["drawn", "existing"]
    assert found[0]["manifest"] == found[1]["manifest"] and found[0]["sizes"] == found[1]["sizes"]
    assert not list((out / "evaluation").glob(".challenge-*"))


def test_another_freeze_gets_another_seed():
    from kintsugi.advisor.zeroshot import challenge

    assert challenge.seed(ARCH, "a" * 64) != challenge.seed(ARCH, "b" * 64)
    assert challenge.seed(ARCH, "a" * 64) != challenge.seed("gfx942", "a" * 64)


def test_challenge_refuses_a_tampered_job_or_an_edited_set(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge

    server, job, out = _frozen_job(tmp_path, monkeypatch)
    _challenge(server, job)
    sizes, manifest = (out / "evaluation/challenge" / n for n in ("sizes.json", "manifest.json"))
    original = sizes.read_text()
    sizes.write_text(original.replace('"m": ', '"m": 1', 1))
    with pytest.raises(InvalidArguments, match="edited"):
        _challenge(server, job)
    # Nothing is planned over the edited set either, since a plan draws it again to compare.
    edited = re.escape(
        "evaluation sizes: evaluation/challenge/manifest.json or sizes.json was edited: sizes.json "
        "does not match"
    )
    with pytest.raises(InvalidArguments, match=edited):
        _plan_call(server, job)
    # Dropping a case and re-signing the manifest is still not the set this freeze draws.
    fewer = json.loads(original)[1:]
    sizes.write_text(json.dumps(fewer))
    document = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(dict(document, sizes_sha256=challenge._digest(fewer))))
    with pytest.raises(InvalidArguments, match="not the set this freeze draws"):
        _challenge(server, job)
    # A manifest that does not state its draw parameters gives a plan nothing to draw again.
    resigned = manifest.read_text()
    manifest.write_text("{}")
    with pytest.raises(
        InvalidArguments, match="the manifest of the evaluation sizes is unreadable"
    ):
        _plan_call(server, job)
    assert not (out / "evaluation/plan.json").exists()
    manifest.write_text(resigned)  # as it was
    name = (out / "libraries.sha256").read_text().split("  ")[1].split("\n")[0]
    _writable(out / name)
    (out / name).write_text("x: 1\n")
    with pytest.raises(InvalidArguments, match="mismatch"):
        _challenge(server, job)


def test_challenge_refuses_an_unfrozen_job_and_bad_parameters(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge

    with pytest.raises(challenge.ChallengeError, match="not frozen"):
        challenge.draw(tmp_path)
    for parameters in ({"draws": 0}, {"per_stratum": -1}, {"max_mnk": True}, {"other": 1}):
        with pytest.raises(challenge.ChallengeError, match="must be an integer|unknown"):
            challenge.draw(tmp_path, **parameters)


# --- external trace attestation --------------------------------------------------------------

SERVER_PID = os.getpid()


def _traced_job(tmp_path, monkeypatch, traced=True, **install):
    from kintsugi.advisor.zeroshot import attest

    status = {"status": "ok", "traced": traced, "pid": 99 if traced else None, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: status)
    return _frozen_job(tmp_path, monkeypatch, **install)


def _trace(out, pids=None, drop=(), extra=(), label="a"):
    """An strace -f log of the fake job, with each worker created by the server, writing its
    record and exiting, and the server writing the job record. ``drop`` omits kinds of lines."""
    flags = "O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666"
    lines = [f'{SERVER_PID} execve("/usr/bin/python3", ["python3"], 0x7ffc /* 9 vars */) = 0']
    for layout in fakes.LAYOUTS:
        pid = (pids or {}).get((label, layout), SERVER_PID)
        record = f"{out}/{driver.slug(label)}/record_{layout}.json"
        if pid != SERVER_PID and "clone" not in drop:
            lines.append(f"{SERVER_PID} clone(child_stack=NULL, flags=SIGCHLD) = {pid}")
        if "record" not in drop:
            lines.append(f'{pid} openat(AT_FDCWD, "{record}", {flags}) = 5')
        if pid != SERVER_PID and "exit" not in drop:
            lines.append(f"{pid} +++ exited with 0 +++")
    lines += [f"{SERVER_PID} {line}" for line in extra]
    if "job" not in drop:
        lines.append(f'{SERVER_PID} openat(AT_FDCWD, "{out}/zero-shot-job.json", {flags}) = 5')
    target = out.parent / "trace.txt"
    target.write_text("".join(line + "\n" for line in lines))
    return str(target)


WORKERS = {("a", layout): 4000 + index for index, layout in enumerate(fakes.LAYOUTS)}


def test_attest_binds_a_trace_of_the_job_to_the_freeze(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import attest

    _, job, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    assert attest.main([_trace(out, WORKERS), "--job", str(out)]) == 0
    clean = json.loads((out / attest.OUTPUT).read_text())
    assert clean["status"] == "clean" and clean["events"] > 0
    assert clean["freeze_digest"] == job["result"]["freeze"]["digest"]
    assert clean["binding"] == {
        "server_pid": SERVER_PID,
        "tracer": {"status": "ok", "traced": True, "pid": 99, "comm": "strace"},
        "processes": 5,
        "workers": 4,
    }
    assert attest.load(out, clean["freeze_digest"])["status"] == "clean"
    assert attest.load(out, "0" * 64)["status"] == "refused"
    for extra, status in (
        (['openat(AT_FDCWD, "x.yaml", O_RDONLY) = 3'], "inconclusive"),  # no initial cwd
        (["not a syscall line"], "inconclusive"),
        ([f'openat(AT_FDCWD, "{tmp_path}/denied/a.yaml", O_RDONLY) = 3'], "violations"),
        ([f'openat(AT_FDCWD, "/safe/a", O_RDONLY) = 3<{tmp_path}/denied/b>'], "violations"),
    ):
        assert attest.main([_trace(out, WORKERS, extra=extra), "--job", str(out)]) == 1
        assert json.loads((out / attest.OUTPUT).read_text())["status"] == status
    assert attest.main([_trace(out, WORKERS), "--job", str(tmp_path)]) == 2  # not frozen


@pytest.mark.parametrize(
    "drop, words",
    [
        ("job", "no traced process wrote the job record"),
        ("record", "is not seen writing its record"),
        ("clone", "does not descend from the server"),
        ("exit", "ends before the worker"),
        ("all", "is not in the trace"),
        ("unrelated", "is not in the trace"),
    ],
)
def test_attest_refuses_a_trace_that_is_not_of_the_job(tmp_path, monkeypatch, capsys, drop, words):
    from kintsugi.advisor.zeroshot import attest

    _, _, out = _traced_job(tmp_path, monkeypatch, pids=WORKERS)
    trace = _trace(out, WORKERS, drop=(drop,))
    if drop == "all":
        Path(trace).write_text("")
    elif drop == "unrelated":
        Path(trace).write_text(f'openat(AT_FDCWD, "{tmp_path}/ok.py", O_RDONLY) = 3\n')
    assert attest.main([trace, "--job", str(out)]) == 2
    assert words in capsys.readouterr().err and not (out / attest.OUTPUT).exists()


def test_attest_refuses_a_job_that_was_not_traced(tmp_path, monkeypatch, capsys):
    from kintsugi.advisor.zeroshot import attest

    _, job, out = _traced_job(tmp_path, monkeypatch, traced=False)
    assert job["result"]["file_read_audit"]["session"]["external_trace"]["status"] == "not traced"
    assert attest.main([_trace(out), "--job", str(out)]) == 2
    assert "did not run under a tracer" in capsys.readouterr().err
    assert attest.load(out, job["result"]["freeze"]["digest"])["status"] == "unavailable"


def test_a_stored_audit_is_validated_when_it_is_loaded(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import attest

    _, job, out = _traced_job(tmp_path, monkeypatch)
    digest = job["result"]["freeze"]["digest"]
    assert attest.main([_trace(out), "--job", str(out)]) == 0
    stored = json.loads((out / attest.OUTPUT).read_text())
    for edit in (
        {"schema": "kintsugi.external-audit/1"},
        {"status": "clean", "counts": dict(stored["counts"], unresolved=3)},
        {"events": 0},
        {"binding": {}},
        {"trace_sha256": None},
    ):
        (out / attest.OUTPUT).write_text(json.dumps(dict(stored, **edit)))
        found = attest.load(out, digest)
        assert found["status"] == "unavailable" and "malformed" in found["reason"], edit
    (out / attest.OUTPUT).write_text(json.dumps({"freeze_digest": digest, "status": "clean"}))
    assert attest.load(out, digest)["status"] == "unavailable"


# --- evaluation plan, results, parity, acceptance check ------------------------------------

LABEL = "f8->b8/f32"
BAR = {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"min_speedup": 1.0}}
CONDITION_FLAGS = sorted(
    {
        token
        for entry in fakes.condition_settings()[0].values()
        for token in entry["arguments"].split()
        if token.startswith("--")
    }
)
HELP = "usage: fakebench\n" + "".join(
    f"  {flag} X\n"
    for flag in "--type --layout --lib --size --batch_count --init --rotating --flush --warm "
    "--iters --all".split() + CONDITION_FLAGS
)


def methodology(**changes):
    """A complete methodology for a bench that takes the type label as it is."""

    def item(value, status="documented", **more):
        source = "product methodology, section X"
        return {"value": value, "source": source, "status": status, **more}

    select = "--type {type} --layout {layout} --lib {library_dir}"
    case = "--size {m}x{n}x{k} --batch_count {batch} --init {initialization}"
    commands = {
        "timing": f"fakebench time {case} {select} --rotating {{rotating_buffer}} "
        "{icache_flush} --warm {warmup_iterations} --iters {iterations} {condition}",
        "library_load_proof": "fakebench load --all",
    }
    conditions, condition_sizes = fakes.condition_settings()
    document = {
        "schema": "kintsugi.eval-methodology/2",
        "conditions": conditions,
        "steps": {
            name: {"command": command, "source": "owner note", "status": "owner-instruction"}
            for name, command in commands.items()
        },
        "settings": {
            "initialization": item("trig_float"),
            "rotating_buffer": item(512),
            "icache_flush": item(True, flag="--flush"),
            "iterations": item(20),
            "warmup_iterations": item(10),
            "library_dirs": item({"zero-shot": "libs/zero-shot", "baseline": "libs/baseline"}),
            "load_evidence": item("the load line of the fake bench, on each side"),
            "uid_capture": item("solution uid field"),
            "aggregation": item("geomean"),
            "condition_sizes": condition_sizes,
        },
    }
    for path, value in changes.items():
        section, name, *key = path.split("__")
        if value is None:
            del document[section][name]
        elif key:
            document[section][name][key[0]] = value
        else:
            document[section][name] = value
    return document


def _plan_call(server, job, **arguments):
    call = dict({"job_id": job["job_id"], "methodology": methodology()}, **arguments)
    return server.handlers.call("kintsugi_evaluation_plan", call)


def _planned(tmp_path, monkeypatch, labels=(LABEL,), **arguments):
    from kintsugi.advisor.zeroshot import evaluation

    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=labels)
    _challenge(server, job)
    return server, job, out, _plan_call(server, job, **arguments)


# The condition catalog of a plan, and the request each parity replay reads back from a planned
# command, come from the generator's data-type and activation tables. Without the generator a
# plan is diagnostic and the parity unavailable. A test that asserts a promotion plan, complete
# results or a parity count carries the generator mark; a refusal or a named gap does not.


@pytest.mark.generator
def test_a_plan_times_every_challenge_case_on_both_sides(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    document = json.loads((out / "evaluation/plan.json").read_text())
    assert plan["label"] == "acceptance" and not plan["flags_validated"]
    assert plan["flags_detail"] == "no bench --help capture"
    # Timing and the load proof are all a plan holds. No step tests a kernel's output.
    assert set(document["steps"]) == {"timing", "library_load_proof"}
    timing = document["steps"]["timing"]
    assert plan["counts"] == {"timing": len(timing)}
    sides, bare = {}, {}
    for entry in timing:
        # The two sides of a case differ in the library directory of their side only. They
        # have one --lib option, in the same place, and every other word the same.
        library = f"--lib libs/{entry['side']} "
        assert library in entry["options"] and entry["library_dir"] == f"libs/{entry['side']}"
        assert entry["options"].count("--lib") == entry["options"].count("libs/") == 1
        sides.setdefault(entry["case"], set()).add(
            entry["options"].replace(library, "--lib LIBRARY ")
        )
        bare.setdefault(entry["case"], set()).add(entry["options"].replace(library, ""))
        assert "--rotating 512 --flush --warm 10 --iters 20" in entry["options"]
        assert (entry["iterations"], entry["warmup_iterations"]) == (20, 10)
        assert "--init trig_float " in entry["options"] and entry["initialization"] == "trig_float"
        # Each command selects its own library's type and layout.
        assert f"--type {LABEL} --layout {entry['layout']} " in entry["options"]
    assert len(timing) == 2 * len(sides)
    assert all(len(options) == 1 for options in sides.values())
    assert len({next(iter(options)) for options in sides.values()}) == len(sides)
    # Apart from the library, no two cases are one command, wherever the option stands.
    assert all(len(options) == 1 for options in bare.values())
    assert len({next(iter(options)) for options in bare.values()}) == len(bare)
    assert {entry["layout"] for entry in timing} == set(fakes.LAYOUTS)
    assert {entry["sample"] for entry in timing} == {"fresh", "known_failing", "condition"}
    proof = document["steps"]["library_load_proof"]
    assert proof["command"] == "fakebench load --all"
    assert proof["evidence"] == {
        "collect": "the load line of the fake bench, on each side",
        "library_dirs": {"zero-shot": "libs/zero-shot", "baseline": "libs/baseline"},
    }
    assert document["freeze_digest"] == job["result"]["freeze"]["digest"]
    assert plan["plan_sha256"] == _sha(out / "evaluation/plan.json")
    with pytest.raises(InvalidArguments, match="never replaced"):
        _plan_call(server, job)


def _sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "change, words",
    [
        ({"settings__initialization": None}, "initialization: missing"),
        ({"settings__rotating_buffer": None}, "rotating_buffer: missing"),
        ({"settings__icache_flush": None}, "icache_flush: missing"),
        ({"settings__warmup_iterations": None}, "warmup_iterations: missing"),
        ({"settings__aggregation": None}, "aggregation: missing"),
        ({"settings__iterations__source": ""}, "no source"),
        ({"settings__rotating_buffer__status": "guessed"}, "status must be"),
        ({"steps__timing__command": "fakebench {nonsense}"}, "unknown placeholders"),
        # A step that does not select what it claims to measure, or a setting that cannot run.
        ({"steps__timing__command": "true"}, "does not bind .*rotating_buffer"),
        (
            {
                "steps__timing__command": methodology()["steps"]["timing"]["command"].replace(
                    " --lib {library_dir}", ""
                )
            },
            "does not bind library_dirs",
        ),
        ({"settings__library_dirs": None}, "library_dirs: missing"),
        ({"settings__load_evidence": None}, "load_evidence: missing"),
        (
            {"settings__library_dirs__value": {"zero-shot": "libs/a", "baseline": "./libs/a"}},
            "library_dirs: value must be .*two different plain paths",
        ),
        ({"settings__library_dirs__value": {"zero-shot": "libs/a"}}, "library_dirs: value must be"),
        (
            {"settings__library_dirs__value": {"zero-shot": "a --verify", "baseline": "b"}},
            "library_dirs: value must be",
        ),
        (
            {
                "steps__timing__command": "b {m} {n} {k} {initialization} {library_dir} "
                "{rotating_buffer} {icache_flush} {warmup_iterations} {iterations}"
            },
            "does not bind type, layout",
        ),
        (
            {"steps__library_load_proof__command": "b --lib {library_dir} --size {m}"},
            "no value in this step",
        ),
        ({"settings__uid_capture__value": False}, "uid_capture: value must be"),
        ({"settings__warmup_iterations__value": -1}, "warmup_iterations: value must be"),
        ({"settings__iterations__value": True}, "iterations: value must be"),
        # The warm-up count is also the cold-launch count. A Boolean is no count there either.
        ({"settings__warmup_iterations__value": True}, "warmup_iterations: value must be"),
        (
            {"settings__warmup_iterations__value": {"iterations_divided_by": True}},
            "warmup_iterations: value must be",
        ),
        ({"settings__initialization__value": ["trig_float"]}, "initialization: value must be"),
        # A step is as required as a setting, its command is text, and an entry holds the
        # fields of its own section only.
        ({"steps__timing": None}, "step timing: missing"),
        ({"steps__timing__command": ["fakebench"]}, "step timing: the command must be text"),
        ({"settings__iterations__arguments": "--iters"}, "setting iterations: unknown fields"),
    ],
)
def test_an_incomplete_methodology_is_refused(tmp_path, monkeypatch, change, words):
    server, job, _ = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    with pytest.raises(InvalidArguments, match=words):
        _plan_call(server, job, methodology=methodology(**change))


def test_inferred_settings_need_a_source(tmp_path):
    from kintsugi.advisor.zeroshot import evaluation

    document = methodology(settings__iterations__status="inferred")
    evaluation.check_methodology(document)
    document["settings"]["iterations"]["source"] = None
    with pytest.raises(evaluation.EvaluationError, match="no source for its inferred"):
        evaluation.check_methodology(document)


def test_flags_are_validated_only_against_a_help_capture_that_holds_them():
    from kintsugi.advisor.zeroshot import evaluation

    assert evaluation.check_methodology(methodology(), HELP)[2]["validated"] is True
    with pytest.raises(evaluation.EvaluationError, match="--lib"):
        evaluation.check_methodology(methodology(), HELP.replace("--lib", "--library"))
    for capture in (None, "", "  \n"):
        found = evaluation.check_methodology(methodology(), capture)[2]
        assert found == {"validated": False, "detail": "no bench --help capture"}
    bare = methodology(steps__library_load_proof__command="load")
    found = evaluation.check_methodology(bare, HELP)[2]
    assert found == {"validated": False, "detail": "no flag to check in library_load_proof"}


def test_a_plan_needs_a_frozen_job_and_a_challenge_set(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    with pytest.raises(evaluation.EvaluationError, match="not frozen"):
        evaluation.plan(tmp_path, methodology())
    server, job, _ = _frozen_job(tmp_path, monkeypatch)
    with pytest.raises(InvalidArguments, match="evaluation sizes first"):
        _plan_call(server, job)


def test_an_incomplete_freeze_needs_its_exact_reasons_and_is_diagnostic(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=("a", "b"), gate_passes=False)
    server = fakes.server(tmp_path)
    job = build(server)
    _challenge(server, job)
    with pytest.raises(InvalidArguments, match="acknowledge"):
        _plan_call(server, job)
    with pytest.raises(InvalidArguments, match="acknowledge"):
        _plan_call(server, job, acknowledge=["gap"])
    reasons = job["result"]["verdict"]["reasons"]
    plan = _plan_call(server, job, acknowledge=reasons)
    assert plan["label"] == "diagnostic"
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert not acceptance["passes"] and acceptance["checks"]["plan"]["status"] == "fail"


def test_an_uncovered_pair_is_never_planned(tmp_path, monkeypatch):
    failed = {(LABEL, "TT"): {"outcome": "failed", "logic_file": None}}
    fakes.install(monkeypatch, labels=(LABEL,), overrides=failed)
    server = fakes.server(tmp_path)
    job = build(server)
    _challenge(server, job)
    _plan_call(server, job, acknowledge=job["result"]["verdict"]["reasons"])
    document = json.loads((Path(job["result"]["out_dir"]) / "evaluation/plan.json").read_text())
    assert [LABEL, "TT"] not in document["covered"]
    assert not any(":TT:" in e["id"] for e in document["steps"]["timing"])


# --- dataset registration ---


def _job_with_guards(tmp_path, session, workers):
    """A job directory holding only what dataset isolation reads, the session and the audits."""
    (tmp_path / "audit").mkdir()
    for index, (denied, allowed) in enumerate(workers):
        document = {"denied_roots": denied, "allowed_roots": allowed}
        (tmp_path / "audit" / f"a_{index}.json").write_text(json.dumps(document))
    denied, allowed = session
    record = {"status": "guarded", "deny_roots": denied, "allowed_roots": allowed}
    return {"file_read_audit": {"session": record}}


def test_a_dataset_is_isolated_only_if_every_guard_refused_it(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    held, work = tmp_path / "held", tmp_path / "held" / "work"
    work.mkdir(parents=True)
    suite, inside = held / "suite.csv", work / "suite.csv"
    for path in (suite, inside):
        path.write_text("m,n,k\n1,2,3\n")
    job = _job_with_guards(tmp_path, ([str(held)], [str(work)]), [([str(held)], [str(work)])] * 2)
    found = evaluation.register_dataset(suite, tmp_path, job)
    assert found["withheld_from_build"] == "proven" and len(found["sha256"]) == 64
    assert found["use"].startswith("registered only") and found["bytes"] == suite.stat().st_size
    # The allowed work directory inside the denied root could be read, so it is not isolated.
    found = evaluation.register_dataset(inside, tmp_path, job)
    assert (
        found["withheld_from_build"] == "unproven" and "the session was allowed" in found["detail"]
    )
    link = tmp_path / "link.csv"
    link.symlink_to(suite)  # judged by its target
    assert evaluation.register_dataset(link, tmp_path, job)["path"] == str(suite)
    with pytest.raises(evaluation.EvaluationError, match="not a regular file"):
        evaluation.register_dataset(held, tmp_path, job)
    with pytest.raises(evaluation.EvaluationError, match="cannot be read"):
        evaluation.register_dataset(tmp_path / "absent.csv", tmp_path, job)
    monkeypatch.setattr(evaluation, "MAX_DATASET_BYTES", 4)
    with pytest.raises(evaluation.EvaluationError, match="larger than 4 bytes"):
        evaluation.register_dataset(suite, tmp_path, job)


def test_one_workers_deny_root_does_not_prove_isolation(tmp_path):
    from kintsugi.advisor.zeroshot import evaluation

    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "suite.csv").write_text("x\n")
    workers = [([str(sibling)], []), ([], [])]
    job = _job_with_guards(tmp_path, ([], []), workers)
    found = evaluation.register_dataset(sibling / "suite.csv", tmp_path, job)
    assert (
        found["withheld_from_build"] == "unproven" and "the session was allowed" in found["detail"]
    )
    job["file_read_audit"]["session"]["deny_roots"] = [str(sibling)]
    found = evaluation.register_dataset(sibling / "suite.csv", tmp_path, job)
    assert found["withheld_from_build"] == "unproven" and "worker of a_1.json" in found["detail"]
    job["file_read_audit"]["session"]["status"] = "no session guard"
    found = evaluation.register_dataset(sibling / "suite.csv", tmp_path, job)
    assert found["detail"] == "the job records no session guard"


def test_the_server_never_reads_a_dataset_it_is_denied_or_one_outside_its_roots(
    tmp_path, monkeypatch, session_guard
):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    denied = tmp_path / "denied" / "suite.csv"  # the session cannot even create it
    with pytest.raises(
        InvalidArguments, match="denied to this server, which reads no existing logic"
    ):
        _plan_call(server, job, dataset=str(denied))
    assert session_guard.violations == []  # refused without touching it
    outside = tmp_path.parent / f"{tmp_path.name}-outside.csv"
    outside.write_text("x\n")
    with pytest.raises(InvalidArguments, match="inside the work directory or an evaluation root"):
        _plan_call(server, job, dataset=str(outside))
    server.evaluation_roots = [tmp_path.parent]
    plan = _plan_call(server, job, dataset=str(outside), acceptance_criteria=BAR)
    assert plan["dataset"]["withheld_from_build"] == "unproven"
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert (
        acceptance["checks"]["dataset"]["status"] == "fail"
        and "dataset" in acceptance["not_passed"]
    )


# --- results ---


def _rows(out, receipt):
    """One result row per planned step of the plan."""
    plan = json.loads((out / "evaluation/plan.json").read_text())
    steps, rows = plan["steps"], []
    for entry in steps["timing"]:
        row = {"id": entry["id"], "options": entry["options"]}
        row["time_us"] = 10.0 if entry["side"] == "zero-shot" else 12.0
        row["solution_uid"] = fakes.BASELINE_UID
        if entry["side"] == "zero-shot":
            row["solution_uid"] = fakes.uid(entry["type"], entry["layout"], 0)
        rows.append(row)
    shas = [line.split("  ")[0] for line in steps["library_load_proof"]["libraries"]]
    rows.append({"id": "library-load-proof", "loaded_sha256": shas})
    for row in rows:
        row.update(freeze_digest=plan["freeze_digest"], plan_sha256=receipt)
    return rows


def _break(rows, kind):
    """``rows`` with one aspect broken."""
    timed = rows[0]  # a zero-shot row, since the plan lists that side first
    if kind == "missing":
        return rows[1:]
    if kind == "foreign":
        timed["solution_uid"] = 999999
    elif kind == "other-library":  # a frozen UID, of another layout's library
        layout = next(name for name in fakes.LAYOUTS if f":{name}:" not in timed["id"])
        timed["solution_uid"] = fakes.uid("f", layout, 0)
    elif kind == "options":
        timed["options"] = "other"
    elif kind == "load":
        return [r for r in rows if r["id"] != "library-load-proof"]
    elif kind == "load-short":
        rows[-1]["loaded_sha256"] = rows[-1]["loaded_sha256"][1:]
    elif kind == "unexpected":
        rows.append(dict(timed, id="timing:unplanned"))
    elif kind == "duplicate":
        rows.append(dict(timed))
    elif kind == "no-time":
        del timed["time_us"]
    elif kind == "zero-time":
        timed["time_us"] = 0
    elif kind == "no-uids":  # all but one case lose their launched kernel
        for row in rows[1:]:
            row.pop("solution_uid", None)
    return rows


def _write(out, rows, name="ok", files=1):
    directory = out.parent / f"results-{name}"
    directory.mkdir()
    for index in range(files):
        (directory / f"bench-{index}.json").write_text(json.dumps(rows[index::files]))
    return str(directory)


def _record(server, job, results_dir, receipt):
    call = {"job_id": job["job_id"], "results_dir": results_dir, "plan_sha256": receipt}
    return server.handlers.call("kintsugi_record_evaluation", call)


def _replay(agree=True):
    def replay(arch, logic_file, shapes):
        layout = Path(logic_file).stem.split("_")[-1]
        return [fakes.uid(LABEL, layout, 0 if agree else 1) for _ in shapes]

    return replay


def _attested(tmp_path, monkeypatch, **arguments):
    """A planned job whose session was traced, with a clean external audit of its trace."""
    from kintsugi.advisor.zeroshot import attest

    status = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: status)
    server, job, out, plan = _planned(tmp_path, monkeypatch, **arguments)
    assert attest.main([_trace(out, label=LABEL), "--job", str(out)]) == 0
    return server, job, out, plan


@pytest.mark.generator
def test_complete_results_record_and_promote(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    assert plan["flags_validated"] is True
    recorded = _record(server, job, _write(out, _rows(out, receipt), files=3), receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    assert recorded["evaluation_only"] and recorded["plan_sha256"] == receipt
    parity = recorded["kernel_match"]
    planned = plan["counts"]["timing"] // 2
    assert parity["status"] == "ok" and parity["agree"] == parity["cases"] == planned
    bar = recorded["speedup"]
    assert bar["passes"] is True and bar["fresh"]["measured"] == bar["fresh"]["cases"]
    assert bar["criteria"]["min_speedup"]["measured"] == pytest.approx(1.2)
    assert bar["known_failing_sizes"]["cases"] == 4  # summarized apart from the fresh sample
    assert fakes.load(out / "evaluation/results.json") == {
        k: v for k, v in recorded.items() if k != "job_id"
    }
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["passes"], acceptance["checks"]
    assert acceptance["checks"]["device_profile"]["detail"].startswith("unknown profile")
    assert acceptance["checks"]["acceptance_criteria"]["detail"].startswith(
        "min_speedup pass: measured 1.2"
    )
    assert "changes nothing" in acceptance["advisory"]
    with pytest.raises(InvalidArguments, match="results exist"):
        _plan_call(server, job)


@pytest.mark.generator
def test_an_unattested_job_or_unvalidated_flags_are_not_eligible(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    receipt = plan["plan_sha256"]
    assert (
        _record(server, job, _write(out, _rows(out, receipt)), receipt)["status"] == "checks_passed"
    )
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert not acceptance["passes"] and acceptance["not_passed"] == [
        "external_audit",
        "bench_flags",
    ]
    assert acceptance["checks"]["bench_flags"] == {
        "status": "unavailable",
        "detail": "no bench --help capture",
    }


@pytest.mark.parametrize(
    "kind, words",
    [
        ("missing", "no result for {id}"),
        ("foreign", "SolutionUID 999999 is not a kernel of this library: {id}"),
        ("other-library", "SolutionUID {solution_uid} is not a kernel of this library: {id}"),
        ("options", "the command differs from the planned one"),
        ("load", "no result for library-load-proof"),
        ("load-short", "not every frozen library was loaded"),
        ("unexpected", "unexpected result: timing:unplanned"),
        ("duplicate", "duplicate result: {id} (2 records)"),
        ("no-time", "no time reported"),
        ("zero-time", "no time reported"),
        ("no-uids", "no SolutionUID reported"),
    ],
)
def test_each_result_gap_is_a_named_reason(tmp_path, monkeypatch, kind, words):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    timed, launched = rows[0], rows[0]["solution_uid"]  # the row ``_break`` changes
    assert timed["id"].startswith("timing:")
    rows = _break(rows, kind)
    if kind == "other-library":  # a kernel the freeze holds, of another layout's library
        frozen = server.handlers.call("kintsugi_freeze_check", {"job_id": job["job_id"]})
        owners = [
            i["layout"] for i in frozen["published"] if timed["solution_uid"] in i["solution_uids"]
        ]
        assert len(owners) == 1 and f":{owners[0]}:" not in timed["id"]
        assert timed["solution_uid"] != launched
    words = words.format(**timed)  # the reason names the step, and the kernel where it has one
    recorded = _record(server, job, _write(out, rows, kind), receipt)
    assert recorded["status"] == "checks_failed"
    assert any(words in reason for reason in recorded["reasons"]), recorded["reasons"][:6]


@pytest.mark.generator
def test_missing_kernel_ids_never_pass_parity(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    receipt = plan["plan_sha256"]
    rows = _break(_rows(out, receipt), "no-uids")
    recorded = _record(server, job, _write(out, rows), receipt)
    parity = recorded["kernel_match"]
    planned = plan["counts"]["timing"] // 2
    assert parity["status"] == "mismatch" and parity["cases"] == planned
    assert parity["agree"] == 1 and parity["unlaunched"] == planned - 1
    assert "kernel match: mismatch" in recorded["reasons"]


@pytest.mark.parametrize("order", ["first", "last", "other-file-first", "other-file-last"])
def test_two_records_of_one_step_are_a_duplicate_whatever_their_order(tmp_path, monkeypatch, order):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    # A second record of one timing step, with another measurement. Neither is chosen.
    other = dict(rows[0], time_us=rows[0]["time_us"] * 3)
    assert other["id"].startswith("timing:")
    if order in ("first", "last"):
        directory = Path(_write(out, [other, *rows] if order == "first" else [*rows, other]))
    else:
        directory = Path(_write(out, rows))  # bench-0.json
        name = "attempt.json" if order == "other-file-first" else "later.json"
        (directory / name).write_text(json.dumps(other))
    recorded = _record(server, job, str(directory), receipt)
    assert recorded["status"] == "checks_failed"
    assert recorded["results"] == len(rows) + 1
    reason = f"duplicate result: {other['id']} (2 records)"
    assert reason in recorded["reasons"]
    assert sum(r.startswith("duplicate result") for r in recorded["reasons"]) == 1
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["checks"]["results"]["status"] == "fail"
    assert reason in acceptance["checks"]["results"]["detail"]
    assert not acceptance["passes"] and "results" in acceptance["not_passed"]


@pytest.mark.generator
def test_every_ingest_is_kept_and_the_latest_is_the_one_evaluated(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    short = _break(_rows(out, receipt), "no-time")
    first = _record(server, job, _write(out, short, "short"), receipt)
    assert first["status"] == "checks_failed"
    assert [item["reasons"] for item in first["result_sets"]] == [1]
    again = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert again["status"] == "checks_passed", again["reasons"][:5]
    assert [(item["result_set"], item["reasons"]) for item in again["result_sets"]] == [
        (1, 1),
        (2, 0),
    ]
    # results.json is derived. Without it the review is the same and the result sets are kept
    # (the acceptance check, which compares the two, then fails).
    check = {"job_id": job["job_id"]}
    assert server.handlers.call("kintsugi_acceptance_check", check)["passes"]
    (out / "evaluation/results.json").unlink()
    assert evaluation.review(out) == {k: v for k, v in again.items() if k != "job_id"}
    acceptance = server.handlers.call("kintsugi_acceptance_check", check)
    assert not acceptance["passes"] and acceptance["not_passed"] == ["results"]
    assert acceptance["checks"]["results"] == {
        "status": "fail",
        "detail": "results.json is not what the plan and the stored result sets produce",
    }
    assert sorted(p.name for p in (out / "evaluation/result-sets").iterdir()) == [
        "0001.json",
        "0002.json",
    ]


@pytest.mark.generator
def test_no_verdict_on_a_kernels_output_is_read(tmp_path, monkeypatch):
    """Kintsugi tests no kernel. A row is its measurement, its options and its launched UID,
    and a pass or fail a runner attaches to it is not part of the evaluation."""
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    plain = _record(server, job, _write(out, rows, "plain"), receipt)
    marked = [dict(row, passed=False, verified=False) for row in rows]
    again = _record(server, job, _write(out, marked, "marked"), receipt)
    assert plain["status"] == again["status"] == "checks_passed"
    assert again["speedup"] == plain["speedup"] and again["kernel_match"] == plain["kernel_match"]


def test_results_for_another_freeze_or_plan_are_refused_without_echoing_them(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    # A well-formed digest of another freeze, and a value that is no digest.
    for number, foreign in enumerate(("f" * 64, "SECRET-VALUE")):
        rows = _rows(out, receipt)
        assert rows[0]["freeze_digest"] != foreign
        rows[0]["freeze_digest"] = foreign
        refusal = f"another freeze: 1 of {len(rows)} rows"
        with pytest.raises(InvalidArguments, match=refusal) as refused:
            _record(server, job, _write(out, rows, f"freeze-{number}"), receipt)
        assert foreign not in str(refused.value)
        assert not (out / "evaluation/result-sets").exists()
    rows = _rows(out, receipt)
    del rows[3]["plan_sha256"]
    rows[4]["plan_sha256"] = "0" * 64
    with pytest.raises(InvalidArguments, match="not produced under this plan: 2 of"):
        _record(server, job, _write(out, rows, "plan"), receipt)
    with pytest.raises(InvalidArguments, match="not the sha256 of the plan this session issued"):
        _record(server, job, _write(out, _rows(out, receipt), "receipt"), "0" * 64)
    assert not (out / "evaluation/result-sets").exists()  # a refused result set stores nothing


def test_result_inputs_are_bounded_regular_files_inside_the_servers_roots(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    good = Path(_write(out, _rows(out, receipt)))
    with pytest.raises(InvalidArguments, match="inside the work directory or an evaluation root"):
        _record(server, job, "/etc", receipt)
    link = tmp_path / "linked-results"
    link.symlink_to(good)
    with pytest.raises(evaluation.EvaluationError, match="not a link"):
        evaluation.record(out, link, plan_sha256=receipt)
    special = tmp_path / "special"
    special.mkdir()
    (special / "rows.json").symlink_to(good / "bench-0.json")
    with pytest.raises(InvalidArguments, match="rows.json is not a regular file"):
        _record(server, job, str(special), receipt)
    (special / "rows.json").unlink()
    with pytest.raises(InvalidArguments, match="holds 0 .json files"):
        _record(server, job, str(special), receipt)
    (special / "rows.json").write_text('{"id": "x", "note": "PRIVATE"')
    with pytest.raises(InvalidArguments, match="rows.json is not JSON") as refused:
        _record(server, job, str(special), receipt)
    assert "PRIVATE" not in str(refused.value)
    (special / "rows.json").write_text('["PRIVATE"]')
    with pytest.raises(InvalidArguments, match="not a JSON object or a list of them"):
        _record(server, job, str(special), receipt)
    monkeypatch.setattr(evaluation, "MAX_RESULT_BYTES", 64)
    with pytest.raises(InvalidArguments, match="exceed 64 bytes"):
        _record(server, job, str(good), receipt)
    monkeypatch.setattr(evaluation, "MAX_RESULT_FILES", 0)
    with pytest.raises(InvalidArguments, match="1 to 0 are read"):
        _record(server, job, str(good), receipt)
    assert not (out / "evaluation/result-sets").exists()


def test_malformed_rows_are_counted_and_keep_the_results_incomplete(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    rows += [{"id": 7}, dict(rows[0], solution_uid=1.5), dict(rows[1], time_us="fast")]
    recorded = _record(server, job, _write(out, rows), receipt)
    assert "3 malformed result rows were not read" in recorded["reasons"]
    assert recorded["status"] == "checks_failed"


@pytest.mark.generator
def test_parity_counts_mismatches_and_fails_closed(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    monkeypatch.setattr(evaluation, "predict", _replay(agree=False))
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    parity = recorded["kernel_match"]
    assert parity["status"] == "mismatch" and parity["agree"] == 0 and parity["mismatches"]

    def missing(*_):
        raise ValueError("origami-score is not installed")

    monkeypatch.setattr(evaluation, "predict", missing)
    again = evaluation.review(out)
    assert (
        again["kernel_match"]["status"] == "unavailable"
        and "kernel match: unavailable" in again["reasons"]
    )
    # A replay that predicts fewer cases than it was given is not an agreement.
    monkeypatch.setattr(
        evaluation, "predict", lambda arch, logic, shapes: _replay()(0, logic, shapes[:1])
    )
    assert "1 of" in evaluation.review(out)["kernel_match"]["reason"]
    # Nor is one by another scorer module than the frozen job recorded.
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: "9" * 64)
    found = evaluation.review(out)["kernel_match"]
    assert (
        found["status"] == "unavailable"
        and "not the one the frozen job recorded" in found["reason"]
    )


# --- the promotion bar and the plan's identity ---


@pytest.mark.parametrize(
    "bar, words",
    [
        ({}, "must be a kintsugi.acceptance-criteria/1 document"),
        ({"min_speedup": 1.0}, "must be a kintsugi.acceptance-criteria/1 document"),
        ({"schema": "kintsugi.acceptance-criteria/1", "criteria": {}}, "at least one"),
        (
            {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"fastest": 1}},
            "unknown criterion",
        ),
        (dict(BAR, late=1), "unknown late"),
        (
            {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"min_speedup": True}},
            "finite number",
        ),
        ({"schema": "kintsugi.acceptance-criteria/1", "criteria": {"min_speedup": 0}}, "positive"),
        (
            {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"max_slower_fraction": 2}},
            "finite number in range",
        ),
    ],
)
def test_a_bar_that_cannot_be_evaluated_is_refused(tmp_path, monkeypatch, bar, words):
    server, job, _ = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    with pytest.raises(InvalidArguments, match=words):
        _plan_call(server, job, acceptance_criteria=bar)


@pytest.mark.generator
def test_a_bar_is_evaluated_on_the_measurements(tmp_path, monkeypatch):
    high = {
        "schema": "kintsugi.acceptance-criteria/1",
        "criteria": {"min_speedup": 100000, "min_geomean_speedup": 1.1, "max_slower_fraction": 0},
    }
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=high, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    recorded = _record(server, job, _write(out, rows, "measured"), receipt)
    criteria = recorded["speedup"]["criteria"]
    assert recorded["status"] == "checks_passed" and recorded["speedup"]["passes"] is False
    assert criteria["min_speedup"]["status"] == "fail"
    assert criteria["min_geomean_speedup"]["status"] == "pass"
    assert criteria["max_slower_fraction"] == {
        "required": 0,
        "measured": 0.0,
        "status": "pass",
        "over": "fraction of the fresh cases whose ratio is below 1",
    }
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert not acceptance["passes"] and acceptance["not_passed"] == ["acceptance_criteria"]
    assert (
        "min_speedup fail: measured 1.2, required 100000"
        in acceptance["checks"]["acceptance_criteria"]["detail"]
    )
    # Without a measurement on both sides of every fresh case no criterion can be evaluated.
    for row in rows:
        row.pop("time_us", None)
    recorded = _record(server, job, _write(out, rows, "unmeasured"), receipt)
    assert {c["status"] for c in recorded["speedup"]["criteria"].values()} == {"unavailable"}
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["checks"]["acceptance_criteria"]["status"] == "unavailable"


@pytest.mark.generator
def test_a_plan_changed_after_it_was_issued_is_never_read(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    assert _record(server, job, _write(out, rows), receipt)["status"] == "checks_passed"
    path = out / "evaluation/plan.json"
    original = path.read_text()
    path.chmod(0o644)
    document = json.loads(original)
    # A lower bar under the digest of the issued one, and one case fewer to answer for.
    document["acceptance_criteria"]["document"]["criteria"]["min_speedup"] = 0.5
    dropped = document["steps"]["timing"][-1]["case"]
    document["steps"]["timing"] = [e for e in document["steps"]["timing"] if e["case"] != dropped]
    path.write_text(json.dumps(document, indent=1) + "\n")
    fewer = [
        dict(row, plan_sha256=_sha(path))
        for row in rows
        if not row["id"].startswith(f"timing:{dropped}:")
    ]
    for call in (
        lambda: _record(server, job, _write(out, fewer, "fewer"), receipt),
        lambda: evaluation.record(out, _write(out, fewer, "cli"), plan_sha256=_sha(path)),
    ):
        with pytest.raises((InvalidArguments, evaluation.EvaluationError), match="changed after"):
            call()
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["checks"]["plan"]["status"] == "fail"
    assert acceptance["checks"]["results"]["status"] == "fail" and not acceptance["passes"]
    # Both gates say why. The plan is not the one its retained receipt names.
    changed = (
        "the plan is not the one issued for this freeze, which its retained receipt names: "
        "it was changed after it was issued"
    )
    assert acceptance["checks"]["plan"]["detail"] == changed
    assert acceptance["checks"]["results"]["detail"] == changed
    # Re-signed too, the digest matches the edited bar, but not the receipt or the result set.
    document["acceptance_criteria"]["sha256"] = evaluation._canonical(
        document["acceptance_criteria"]["document"]
    )
    document["steps"] = json.loads(original)["steps"]
    path.write_text(json.dumps(document, indent=1) + "\n")
    with pytest.raises(InvalidArguments, match="not the one issued for this freeze"):
        _record(server, job, _write(out, rows, "resigned"), receipt)
    with pytest.raises(evaluation.EvaluationError, match="not the one issued for this freeze"):
        evaluation.review(out)
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["checks"]["results"]["status"] == "fail" and not acceptance["passes"]
    assert acceptance["checks"]["plan"] == {"status": "fail", "detail": changed}
    assert acceptance["checks"]["results"]["detail"] == changed
    # With the retained receipt re-signed as well, the receipt the caller kept and the plan
    # the stored result set was recorded under are still the issued plan's.
    kept = out / "evaluation/receipt.json"
    issued = kept.read_text()
    kept.chmod(0o644)
    kept.write_text(json.dumps(dict(json.loads(issued), plan_sha256=_sha(path))) + "\n")
    with pytest.raises(InvalidArguments, match="not the one issued under this plan_sha256"):
        _record(server, job, _write(out, rows, "receipt-resigned"), receipt)
    with pytest.raises(evaluation.EvaluationError, match="recorded under another plan"):
        evaluation.review(out)
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    assert acceptance["checks"]["results"]["status"] == "fail" and not acceptance["passes"]
    # The session that issued the plan plans nothing again over a receipt that names another
    # plan, over one that is no receipt, or without one.
    refusal = re.escape(
        f"evaluation/receipt.json of {job['job_id']}, which stores the sha256 of the plan this "
        "session issued, is missing, cannot be read, is not a kintsugi.eval-receipt/1 record, or "
        "holds another plan_sha256; a plan is never replaced"
    )
    with pytest.raises(InvalidArguments, match=refusal):
        _plan_call(server, job)
    kept.write_text("{}\n")
    with pytest.raises(InvalidArguments, match=refusal):
        _plan_call(server, job)
    kept.unlink()
    with pytest.raises(InvalidArguments, match=refusal):
        _plan_call(server, job)
    kept.write_text(issued)
    path.write_text(original)
    assert server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})["passes"]
    other = {"job_id": job["job_id"], "plan_sha256": "0" * 64}
    with pytest.raises(InvalidArguments, match="not the sha256 of the plan this session issued"):
        server.handlers.call("kintsugi_acceptance_check", other)
    server.issued_plans.clear()  # a later session, where the caller's receipt is what is checked
    acceptance = server.handlers.call("kintsugi_acceptance_check", other)
    assert acceptance["checks"]["results"]["status"] == "fail" and not acceptance["passes"]
    assert acceptance["checks"]["results"]["detail"] == (
        "the plan is not the one issued under this plan_sha256"
    )


def test_two_plans_at_once_publish_one(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import evaluation

    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    build_plan, both = evaluation._build, threading.Barrier(2, timeout=30)

    def together(*args, **kwargs):
        document = build_plan(*args, **kwargs)
        both.wait()  # both calls are past the existence check before either publishes
        return document

    monkeypatch.setattr(evaluation, "_build", together)
    found = []

    def call(speedup):
        bar = {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"min_speedup": speedup}}
        try:
            found.append(
                evaluation.plan(out, methodology(), acceptance_criteria=bar)["plan_sha256"]
            )
        except evaluation.EvaluationError as error:
            found.append(str(error))

    threads = [threading.Thread(target=call, args=(speedup,)) for speedup in (1.0, 2.0)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(found, key=len) == [
        "a plan exists for this freeze; it is never replaced",
        _sha(out / "evaluation/plan.json"),
    ]


def test_promotion_without_anything_is_not_eligible(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import acceptance

    result = acceptance.check(tmp_path)
    assert not result["passes"] and result["checks"]["freeze"]["status"] == "fail"
    assert all(g["status"] == "unavailable" for n, g in result["checks"].items() if n != "freeze")
    assert set(result["checks"]) == {"freeze", *acceptance.AFTER_FREEZE}
    _, job, out = _frozen_job(tmp_path, monkeypatch)
    result = acceptance.check(out)
    waiting = ("external_audit", "plan", "bench_flags", "results", "kernel_match")
    waiting += ("baseline_kernel_match", "acceptance_criteria", "device_profile")
    assert result["not_passed"] == list(waiting)
    assert all(result["checks"][name]["status"] == "unavailable" for name in waiting)


# --- coverage variants, tool list and instructions -------------------------------------------

NEW_TOOLS = (
    "kintsugi_freeze_check",
    "kintsugi_evaluation_sizes",
    "kintsugi_evaluation_plan",
    "kintsugi_record_evaluation",
    "kintsugi_acceptance_check",
)


def test_variants_are_returned_only_when_asked(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import coverage

    fakes.install(monkeypatch)
    monkeypatch.setattr(coverage, "report", REAL_REPORT)
    form = {"type": "a", "variant": "v", "class": "c", "status": "scoped"}
    form.update(layouts={"NN": "scoped"}, reasons={"NN": "r"})
    monkeypatch.setattr(coverage, "_VARIANTS", {ARCH: [form]})
    server = fakes.server(tmp_path)
    plain = server.handlers.call("kintsugi_problem_type_support", {"arch": ARCH})
    assert "variants" not in plain
    asked = server.handlers.call("kintsugi_problem_type_support", {"arch": ARCH, "variants": True})
    assert asked["variants"]["counts"]["scoped"] == 1


def test_tools_list_and_instructions_name_every_new_tool():
    from kintsugi.mcp.tools import INSTRUCTIONS, TOOLS, listed_tools

    names = [tool["name"] for tool in listed_tools(50)]
    assert names == [tool["name"] for tool in TOOLS]
    for name in NEW_TOOLS:
        assert name in names and name in INSTRUCTIONS


@pytest.mark.parametrize("name", NEW_TOOLS)
def test_new_tools_reject_unknown_properties(name):
    from kintsugi.mcp.tools import TOOL_SCHEMAS

    assert TOOL_SCHEMAS[name]["additionalProperties"] is False
    arguments = {"job_id": "j", "methodology": {}, "results_dir": "r", "plan_sha256": "0" * 64}
    arguments = {k: v for k, v in arguments.items() if k in TOOL_SCHEMAS[name]["properties"]}
    with pytest.raises(InvalidArguments, match="not a known field"):
        Server("/nonexistent").handlers.call(name, dict(arguments, x=1))
    with pytest.raises(InvalidArguments, match="job_id is required"):
        Server("/nonexistent").handlers.call(name, {})


@pytest.mark.parametrize("name", NEW_TOOLS)
def test_new_tools_serve_only_a_zero_shot_job_of_the_session(tmp_path, name):
    from kintsugi.mcp.tools import TOOL_SCHEMAS

    arguments = {"job_id": "j", "methodology": {}, "results_dir": "r", "plan_sha256": "0" * 64}
    arguments = {k: v for k, v in arguments.items() if k in TOOL_SCHEMAS[name]["properties"]}
    server = Server(tmp_path)
    # For a job of an earlier session the reply says how its directory is checked without one.
    earlier = "unknown job 'j'; known: none; a job of an earlier session is denied"
    with pytest.raises(InvalidArguments, match=earlier):
        server.handlers.call(name, arguments)
    # A finished job that is no zero-shot build, as every job of a normal-mode server is.
    other = server.jobs.start("library", lambda _job: {"outcome": "partial"}, wait=10)
    refusal = f"job {other.id} is succeeded, not a finished zero-shot build"
    with pytest.raises(InvalidArguments, match=refusal):
        server.handlers.call(name, dict(arguments, job_id=other.id))


def test_a_job_that_published_no_library_was_never_frozen_and_gets_no_evaluation(
    tmp_path, monkeypatch
):
    unbuilt = {("a", layout): {"outcome": "failed", "logic_file": None} for layout in fakes.LAYOUTS}
    fakes.install(monkeypatch, overrides=unbuilt)
    server = fakes.server(tmp_path)
    job = build(server)
    assert job["state"] == "failed" and "freeze" not in job["result"]
    known = {"job_id": job["job_id"]}
    # Such a job is a tool error to the client, under its verdict.
    served = server.call_tool({"name": "kintsugi_job", "arguments": known})
    assert served["isError"] is True
    assert served["content"][0]["text"] == "FAILED: no logic file was written"
    refusal = f"job {job['job_id']} was not frozen"
    for call in (
        lambda: _challenge(server, job),
        lambda: _plan_call(server, job),
        lambda: _record(server, job, str(tmp_path), "0" * 64),
    ):
        with pytest.raises(InvalidArguments, match=refusal):
            call()
    assert server.handlers.call("kintsugi_freeze_check", known)["status"] == "not frozen"
    acceptance = server.handlers.call("kintsugi_acceptance_check", known)
    assert not acceptance["passes"] and acceptance["checks"]["freeze"]["status"] == "fail"
    # A freeze put into its directory is not its own, since the job's build issued none.
    out = Path(job["result"]["out_dir"])
    fakes.install(monkeypatch)
    frozen = build(server)
    assert frozen["state"] == "succeeded"
    # What is replaced is the failed job's own directory under the test's, and no other build's.
    assert tmp_path.resolve() in out.resolve().parents
    assert out.resolve() != Path(frozen["result"]["out_dir"]).resolve()
    shutil.rmtree(out)
    shutil.copytree(frozen["result"]["out_dir"], out)
    check = server.handlers.call("kintsugi_freeze_check", known)
    assert check["status"] == "mismatch"
    assert check["detail"] == "a verified freeze, but not the one this job's build issued"
    acceptance = server.handlers.call("kintsugi_acceptance_check", known)
    assert not acceptance["passes"] and acceptance["checks"]["freeze"] == {
        "status": "fail",
        "detail": "not the freeze the job's build issued",
    }
    with pytest.raises(InvalidArguments, match=refusal):
        _challenge(server, job)
