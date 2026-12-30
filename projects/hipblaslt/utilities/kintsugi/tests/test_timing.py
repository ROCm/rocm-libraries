# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot job's ``timing`` covers the request before the job, the verdict that is
published, and the work of an attachment. CPU fakes only."""

import hashlib
import json
import time
import types
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import always_on, coverage, driver, freeze, provenance
from kintsugi.advisor.zeroshot import stages as stages_module
from kintsugi.advisor.zeroshot.oracle import Certificate
from kintsugi.mcp.server import Server

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
ALL = {"description": f"an Origami library of every data type for {ARCH}"}
DELAY_S = 0.25


def _stages(timing):
    return {stage["stage"]: stage for stage in timing["stages"]}


def test_an_mcp_build_is_timed_from_the_request_to_the_verdict_it_publishes(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    # The job reports only what this request pays, so nothing produced earlier in the process
    # and no cache directory may count, whatever an earlier test or the environment set.
    monkeypatch.setattr(stages_module, "_PRODUCED", {})
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    rows = coverage._MATRIX.pop(ARCH)  # cold, so the first request has to enumerate the types

    def enumerate_slowly(arch, progress, workers=1):
        time.sleep(DELAY_S)
        return rows

    real, checks = freeze.verify, []

    def verify(directory):
        checks.append(directory)
        if len(checks) == 1:
            return real(directory)
        time.sleep(DELAY_S)  # the job runner's own check finds the job changed
        return {"status": "mismatch", "dir": str(directory), "detail": "changed after the build"}

    monkeypatch.setattr(coverage, "_compute_matrix", enumerate_slowly)
    monkeypatch.setattr(freeze, "verify", verify)
    with fakes.session(tmp_path):
        server = Server(tmp_path, library_free=True)
        job = server.handlers.call("kintsugi_build_library", dict(ALL, wait_seconds=60))
    result = job["result"]
    timing, stages = result["timing"], _stages(result["timing"])
    assert list(stages)[0] == "request" and list(stages)[-2:] == ["verify", "reverify"]
    # The types were enumerated before the job was admitted, so the job's own lookup is a hit
    # and the cost is reported where it was paid.
    assert stages["request"]["wall_s"] >= DELAY_S > stages["discovery"]["wall_s"]
    produced = timing["discovery"]["matrix"]
    assert produced["computed"] and produced["in_run"] and produced["wall_s"] >= DELAY_S
    # The verdict published is the job runner's, and the time runs to it.
    assert len(checks) == 2
    assert stages["verify"]["freeze_check"] == "verified"
    assert stages["reverify"]["freeze_check"] == timing["freeze_check"] == "failed"
    assert stages["reverify"]["wall_s"] >= DELAY_S
    assert job["state"] == "failed" and result["verdict"]["status"] == "failed"
    assert "changed after the build" in result["verdict"]["reasons"][0]
    assert timing["to_verdict_s"] >= 2 * DELAY_S
    assert timing["to_verdict_s"] >= sum(s["wall_s"] for s in timing["stages"]) - 0.02
    # The sealed record is the one the build wrote. Neither check touched it.
    root = Path(result["out_dir"])
    sealed = (root / "zero-shot-job.json").read_bytes()
    frozen = json.loads((root / "freeze.json").read_text())
    assert hashlib.sha256(sealed).hexdigest() == frozen["job_record"]["sha256"]
    assert real(root)["status"] == "verified"
    sealed_timing = json.loads(sealed)["timing"]
    assert [s["stage"] for s in sealed_timing["stages"]] == [
        "request",
        "discovery",
        "provenance",
        "synthesis",
        "gate",
    ]
    assert "to_verdict_s" not in sealed_timing and sealed_timing["discovery"] == {
        "matrix": produced
    }


NO_FILE = {("a", layout): {"logic_file": None, "outcome": "failed"} for layout in fakes.LAYOUTS}


@pytest.mark.parametrize(
    "overrides, mismatch, check, checks, line",
    [
        (None, False, "verified", 1, "CHECKS PASSED: 4 of 4 libraries built for {} in {} ("),
        (NO_FILE, False, "skipped", 0, "FAILED: 0 of 4 libraries built for {} in {} ("),
        (
            {("a", "NN"): {"kernel_count": 3}},
            False,
            "skipped",
            0,
            "FAILED: 4 of 4 libraries built for {} in {} (",
        ),
        (None, True, "failed", 1, "FAILED: 4 of 4 libraries built for {} in {} ("),
    ],
    ids=["verified", "no file", "freeze refused", "freeze mismatch"],
)
def test_the_cli_says_verified_only_when_the_freeze_verified(
    tmp_path, monkeypatch, capsys, overrides, mismatch, check, checks, line
):
    fakes.install(monkeypatch, overrides=overrides)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    real, calls = freeze.verify, []

    def verify(directory):
        calls.append(directory)
        found = real(directory)
        return dict(found, status="mismatch", detail="tampered") if mismatch else found

    monkeypatch.setattr(freeze, "verify", verify)
    results = []
    build_all = driver.build_all
    monkeypatch.setattr(
        driver, "build_all", lambda *a, **k: results.append(build_all(*a, **k)) or results[-1]
    )
    out = tmp_path / "job"
    assert driver.main(["--arch", ARCH, "--out", str(out)]) == (0 if check == "verified" else 1)
    printed = capsys.readouterr().out.splitlines()[-1]
    assert printed.startswith(line.format(ARCH, out)), printed
    # The line counts the libraries the table holds. The job has a row for each of the four.
    assert len(results[0]["libraries"]) + len(results[0]["mx_libraries"]) == 4
    assert ("freeze verified" in printed) == (check == "verified")
    said = {
        "verified": "freeze verified",
        "failed": "freeze verification failed",
        "skipped": "not frozen",
    }
    assert printed.endswith(f" s); {said[check]}")
    timing = results[0]["timing"]
    assert timing["freeze_check"] == _stages(timing)["verify"]["freeze_check"] == check
    assert len(calls) == checks


def test_attachment_trials_are_counted_apart_from_the_search(monkeypatch):
    key = "S,S,S,S"
    header = {"UseBias": 1, "UseScaleAlphaVec": 1}
    table = {"origami": {ARCH: {key: {"header": header, "files": 1}}}, "arch": {}, "any": {}}
    monkeypatch.setattr(always_on, "type_key", lambda state: key)

    class Oracle:
        """Refuses every kernel of a type with the alpha vector."""

        def __init__(self, arch, ptype):
            self.requested_type, self.derived = ptype, 0
            self.problem, self.problem_name = types.SimpleNamespace(state={}), "P"

        def derive_many(self, genomes):
            self.derived += len(genomes)
            legal = not self.requested_type.get("UseScaleAlphaVec")
            return [
                Certificate(g, legal, [] if legal else ["no alpha vector"], {"MacroTile0": 8})
                for g in genomes
            ]

    base = Oracle(ARCH, {})
    selected = base.derive_many([{"k": 1}, {"k": 2}])
    searched = base.derived
    oracle, derived, report = always_on.attach(
        ARCH, base, selected, ["UseBias", "UseScaleAlphaVec"], table=table
    )
    # Both at once is refused, then the bias alone is accepted, then the vector on top is not.
    assert report["attached"] == ["UseBias"] and "UseScaleAlphaVec" in report["refused"]
    assert report["trials"] == 3 and report["derivations"] == 6
    assert oracle.derived == 2 and len(derived) == 2
    assert base.derived == searched  # the search's counter is the search's
