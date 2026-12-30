# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The zero-shot driver run from the command line has its own session guard. CPU fakes only."""

import json

from kintsugi.advisor.zeroshot import driver, freeze, guard, provenance

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"


def test_the_cli_runs_under_its_own_session_guard(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch)
    session = {"server": provenance.server_mode(True, [])}
    monkeypatch.setattr(provenance, "base", lambda **_: session)
    earlier = tmp_path / "earlier-job"
    earlier.mkdir()
    out = tmp_path / "job"
    assert driver.main(["--arch", ARCH, "--out", str(out)]) == 0
    said = f"\nCHECKS PASSED: 4 of 4 libraries built for {ARCH} in {out} ("
    assert said in capsys.readouterr().out
    assert guard.active() is None  # the guard ended with the build
    job = json.loads((out / "zero-shot-job.json").read_text())
    recorded = job["file_read_audit"]["session"]
    assert recorded["status"] == "guarded" and recorded["violations"] == 0
    # The parent follows the workers' rules, so an earlier job beside this one is denied.
    assert str(earlier) in recorded["deny_roots"] and str(out) in recorded["allowed_roots"]
    audit = json.loads((out / "library-free-audit.json").read_text())
    assert audit["clean"] is True and recorded["audit_file"] == str(out / "library-free-audit.json")
    assert freeze.verify(out)["status"] == "verified"


def test_a_violation_in_the_cli_parent_makes_the_job_incomplete(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    plain = fakes.Pool.worker

    def reads_an_earlier_job(arch, label, layout, out_dir, *rest):
        try:  # the fake pool runs in the parent, under the parent's guard
            open(tmp_path / "earlier-job" / "library.yaml").close()
        except PermissionError:
            pass
        return plain(arch, label, layout, out_dir, *rest)

    fakes.Pool.worker = reads_an_earlier_job
    (tmp_path / "earlier-job").mkdir()
    assert driver.main(["--arch", ARCH, "--out", str(tmp_path / "job")]) == 1
    captured = capsys.readouterr()
    assert f"\nCHECKS FAILED: 4 of 4 libraries built for {ARCH} in " in captured.out
    assert "file-read audit: the session's audit recorded 4 violations" in captured.err
