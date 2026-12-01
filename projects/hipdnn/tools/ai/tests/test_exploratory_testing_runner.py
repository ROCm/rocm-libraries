# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_runner.py.

The runner under test is a fake executable written into a temporary directory; no
scheduler or device is involved.
"""

import importlib.util
import json
import multiprocessing
import stat
import sys
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

RUN_NAME = "20260101-0123456789ab-1"
NOW = "2026-01-01T10:00:00Z"

FAKE_RUNNER = f"""#!{sys.executable}
import json, os, sys, uuid
from pathlib import Path

root = Path(__file__).resolve().parent
args = sys.argv[1:]
with open(root / "calls.log", "a") as f:
    f.write(json.dumps({{"argv": args, "run_id": os.environ.get("XT_RUN_ID")}}) + "\\n")
fixed, cmd = args[:2], args[2]
assert fixed == ["--arch", "gfx942"], fixed
rest = args[3:]
jobs = root / "jobs"
jobs.mkdir(exist_ok=True)
if cmd == "describe":
    print("arch: gfx942\\napproval: per-cycle")
elif cmd == "prepare":
    install = f"{{rest[0][:12]}}-{{rest[1]}}"
    marker = root / ("install-" + install)
    if not marker.exists():
        marker.write_text("")
        job = "prep-" + install
        (jobs / job).write_text(json.dumps({{"run": os.environ["XT_RUN_ID"], "state": "done", "out": ""}}))
    print(install)
elif cmd == "submit":
    job = "job-" + uuid.uuid4().hex[:8]
    (jobs / job).write_text(json.dumps({{"run": os.environ["XT_RUN_ID"], "state": "running", "out": rest[1]}}))
    print(job)
elif cmd == "status":
    print(json.loads((jobs / rest[0]).read_text())["state"])
elif cmd == "fetch":
    out = Path(json.loads((jobs / rest[0]).read_text())["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "outcomes.tsv").write_text("A1/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n")
elif cmd == "list":
    for p in sorted(jobs.iterdir()):
        if json.loads(p.read_text())["run"] == os.environ["XT_RUN_ID"]:
            print(p.name)
else:
    sys.exit(2)
"""


@pytest.fixture(scope="module")
def xr():
    return fx.load_xt("xt_runner")


@pytest.fixture(scope="module")
def xs():
    return fx.load_xt("xt_state")


@pytest.fixture
def fake(tmp_path):
    d = tmp_path / "fake"
    d.mkdir()
    exe = d / "fake-runner"
    exe.write_text(FAKE_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def make_run(
    tmp_path, fake, tester=4, orch=4, at_once=2, envelope=True, approval="per-cycle"
):
    run = fx.make_run_dir(
        tmp_path,
        "cycle 1 testing wave 1",
        runners=(f"alpha {fake} --arch gfx942",),
        envelope=False,
    )
    pin = run / "PIN.md"
    pin.write_text(
        pin.read_text().replace("approval=per-cycle", f"approval={approval}"),
        encoding="utf-8",
    )
    if envelope:
        (run / "c1" / "ENVELOPE.md").write_text(
            "| runner | approved | walltime | at_once | tester_share | orch_share | tester_used | orch_used |\n"
            f"|---|---|---|---|---|---|---|---|\n| alpha | {tester + orch} | 1h | {at_once} | {tester} | {orch} | 0 | 0 |\n",
            encoding="utf-8",
        )
    return run


def calls(fake):
    p = fake.parent / "calls.log"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def counters(xs, run):
    row = xs.parse_envelope((run / "c1" / "ENVELOPE.md").read_text())[0]
    return row["tester_used"], row["orch_used"]


def submit(xr, run, share="tester", out=None, now=NOW):
    out = out or run / "c1" / "out"
    return xr.main(
        [
            "submit",
            str(run),
            "alpha",
            "--share",
            share,
            "--now",
            now,
            "--",
            "inst",
            str(out),
            "lane-a:pat",
            "--env",
            "K=V",
            "--timeout",
            "30",
        ]
    )


def snapshot(run):
    return {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}


def test_runner_gets_registered_argv_and_run_id(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()
    assert job.startswith("job-")
    (call,) = calls(fake)
    # Fixed args come first, then the command and its arguments; no shell is involved.
    assert call["argv"] == [
        "--arch",
        "gfx942",
        "submit",
        "inst",
        str(run / "c1" / "out"),
        "lane-a:pat",
        "--env",
        "K=V",
        "--timeout",
        "30",
    ]
    assert call["run_id"] == RUN_NAME


def test_pin_run_key_names_the_run_id(xr, tmp_path, fake):
    run = make_run(tmp_path, fake)
    with open(run / "PIN.md", "a", encoding="utf-8") as f:
        f.write("run: custom-run-id\n")
    assert submit(xr, run) == 0
    assert calls(fake)[0]["run_id"] == "custom-run-id"


def test_list_is_scoped_to_the_run_id(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    other = tmp_path / "other"
    other.mkdir()
    (fake.parent / "jobs").mkdir()
    (fake.parent / "jobs" / "foreign-1").write_text(
        json.dumps({"run": "another-run", "state": "running", "out": "x"})
    )
    submit(xr, run)
    mine = capsys.readouterr().out.strip()
    assert xr.main(["list", str(run), "alpha"]) == 0
    assert capsys.readouterr().out.split() == [mine]
    assert calls(fake)[-1]["argv"] == ["--arch", "gfx942", "list"]
    assert calls(fake)[-1]["run_id"] == RUN_NAME


def test_submit_records_job_and_writes_only_envelope_and_jobs(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    before = snapshot(run)
    assert submit(xr, run, out=tmp_path / "elsewhere") == 0
    job = capsys.readouterr().out.strip()
    after = snapshot(run)
    changed = {p for p in after if before.get(p) != after[p]}
    assert changed - {p for p in after if p.parts[:2] == ("c1", "jobs")} == {
        Path("c1/ENVELOPE.md")
    }
    assert counters(xs, run) == (1, 0)
    meta = xs.parse_pin((run / "c1" / "jobs" / job / "JOB").read_text())
    assert (meta["runner"], meta["share"], meta["state"]) == (
        "alpha",
        "tester",
        "submitted",
    )


def test_refuses_past_the_share_and_counts_each_share_alone(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, tester=1, orch=1, at_once=5)
    assert submit(xr, run) == 0
    capsys.readouterr()
    assert submit(xr, run) == 1
    err = capsys.readouterr().err
    assert (
        err.startswith("xt_runner.py submit: refused: tester share")
        and err.count("\n") == 1
    )
    assert counters(xs, run) == (1, 0)
    assert len(calls(fake)) == 1  # the refused submit never reached the runner
    assert submit(xr, run, share="orchestrator") == 0
    assert submit(xr, run, share="orchestrator") == 1
    assert counters(xs, run) == (1, 1)


def test_failed_jobs_count_against_the_share(xr, xs, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=1, at_once=5)
    submit(xr, run)
    job = capsys.readouterr().out.strip()
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "failed", "out": "x"})
    )
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out.strip() == "failed"
    assert submit(xr, run) == 1
    assert counters(xs, run) == (1, 0)


def test_refuses_at_jobs_at_once_with_retry_after(xr, xs, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=4, at_once=1)
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()
    assert submit(xr, run) == 1
    cap = capsys.readouterr()
    assert cap.out == "retry-after: 2026-01-01T10:05:00Z\n"
    assert cap.err.startswith("xt_runner.py submit: refused: alpha has 1 jobs at once")
    assert "retry after 2026-01-01T10:05:00Z" in cap.err
    assert counters(xs, run) == (1, 0)
    # Once the job is done the slot frees up.
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": "x"})
    )
    assert submit(xr, run) == 0
    assert counters(xs, run) == (2, 0)


def test_envelope_row_is_required_unless_the_runner_needs_no_approval(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, envelope=False)
    assert submit(xr, run) == 1
    assert "needs an approved envelope" in capsys.readouterr().err
    assert calls(fake) == []
    free = make_run(tmp_path / "free", fake, envelope=False, approval="none")
    assert submit(xr, free) == 0
    job = capsys.readouterr().out.strip()
    assert (free / "c1" / "jobs" / job / "JOB").exists()
    assert not (free / "c1" / "ENVELOPE.md").exists()


def prepare(xr, run, share="orchestrator"):
    return xr.main(
        ["prepare", str(run), "alpha", "--share", share, "0123456789abcdef", "default"]
    )


def test_prepare_records_the_jobs_it_adds_and_counts_each_once(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, at_once=1)
    assert prepare(xr, run) == 0
    assert capsys.readouterr().out.split() == ["0123456789ab-default"]
    assert [p.name for p in (run / "c1" / "jobs").iterdir() if p.is_dir()] == [
        "prep-0123456789ab-default"
    ]
    assert counters(xs, run) == (0, 1)
    meta = xs.parse_pin(
        (run / "c1" / "jobs" / "prep-0123456789ab-default" / "JOB").read_text()
    )
    assert (meta["runner"], meta["share"], meta["state"]) == (
        "alpha",
        "orchestrator",
        "submitted",
    )
    # The runner lists the job, so reconcile finds nothing unlisted.
    xg = fx.load_xt("xt_gate")
    assert xg.main(["reconcile", str(run), "alpha"]) == 0
    assert capsys.readouterr().out == "ok\n"
    # An idempotent prepare adds no job: nothing recorded, nothing counted.
    assert prepare(xr, run) == 0
    assert capsys.readouterr().out.split() == ["0123456789ab-default"]
    assert counters(xs, run) == (0, 1)
    assert len([p for p in (run / "c1" / "jobs").iterdir() if p.is_dir()]) == 1


def test_prepare_lists_before_and_after_and_keeps_argv(xr, tmp_path, fake):
    run = make_run(tmp_path, fake)
    assert prepare(xr, run) == 0
    assert [c["argv"][2:] for c in calls(fake)] == [
        ["list"],
        ["prepare", "0123456789abcdef", "default"],
        ["list"],
    ]
    assert {c["run_id"] for c in calls(fake)} == {RUN_NAME}


def test_prepare_refused_past_the_share_does_not_call_the_runner(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, orch=0)
    assert prepare(xr, run) == 1
    assert "share of alpha spent" in capsys.readouterr().err
    assert calls(fake) == []


def test_fetch_validates_and_copies_outcomes(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    out = tmp_path / "evidence-out"
    submit(xr, run, out=out)
    job = capsys.readouterr().out.strip()
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    assert "outcomes: 1" in capsys.readouterr().out
    assert (run / "c1" / "jobs" / job / "outcomes.tsv").read_text() == (
        out / "outcomes.tsv"
    ).read_text()
    assert xr.main(["status", str(run), "alpha", job]) == 0


def test_unregistered_runner_and_bad_arguments_use_the_error_format(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    assert xr.main(["describe", str(run), "nope"]) == 1
    assert (
        capsys.readouterr().err
        == "xt_runner.py describe: runner 'nope' is not registered in PIN.md\n"
    )
    assert (
        xr.main(["submit", str(run), "alpha", "--share", "tester", "--", "inst"]) == 1
    )
    assert capsys.readouterr().err.startswith("xt_runner.py submit: ")
    assert xr.main(["status", str(run), "alpha", "missing-job"]) == 1
    assert capsys.readouterr().err.startswith("xt_runner.py status: ")


def test_runner_failure_is_reported_and_not_counted(xr, xs, tmp_path, capsys):
    bad = tmp_path / "bad-runner"
    bad.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    bad.chmod(0o755)
    run = fx.make_run_dir(tmp_path, "cycle 1 testing wave 1", runners=(f"alpha {bad}",))
    assert submit(xr, run) == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_runner.py submit: runner alpha submit exited 3: boom")
    assert counters(xs, run) == (0, 0)


def _submit_in_child(xr, run, barrier, results):
    barrier.wait()
    results.put(submit(xr, run))


def test_two_processes_never_exceed_the_share(xr, xs, tmp_path, fake):
    run = make_run(tmp_path, fake, tester=2, orch=0, at_once=99)
    ctx = multiprocessing.get_context("fork")
    n = 4
    barrier, results = ctx.Barrier(n), ctx.Queue()
    procs = [
        ctx.Process(target=_submit_in_child, args=(xr, run, barrier, results))
        for _ in range(n)
    ]
    for p in procs:
        p.start()
    codes = sorted(results.get(timeout=60) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert codes == [0, 0, 1, 1]
    assert counters(xs, run) == (2, 0)
    assert len([d for d in (run / "c1" / "jobs").iterdir() if d.is_dir()]) == 2
