# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's standalone xt_runner.py."""

import importlib.util
import json
import multiprocessing
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-exploratory-testing"
    / "scripts"
)
RUN_NAME = "20260101-0123456789ab-1"
HEAD = "0123456789abcdef0123456789abcdef01234567"
NOW = "2026-01-01T10:00:00Z"


def load_xr():
    spec = importlib.util.spec_from_file_location("xt_runner", SCRIPTS / "xt_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_RUNNER = f"""#!{sys.executable}
import json, os, sys, uuid
from pathlib import Path

root = Path(__file__).resolve().parent
args = sys.argv[1:]
with open(root / "calls.log", "a", encoding="utf-8") as f:
    f.write(json.dumps({{"argv": args, "run_id": os.environ.get("XT_RUN_ID")}}) + "\\n")
fixed, cmd = args[:2], args[2]
assert fixed == ["--arch", "gfx942"], fixed
rest = args[3:]
jobs = root / "jobs"
jobs.mkdir(exist_ok=True)
if cmd == "describe":
    print("arch: gfx942")
    print("variants: default,asan")
    print("approval: per-cycle")
    print("limits: jobs-at-once=2 walltime=04:00:00")
    print("latency: async")
elif cmd == "prepare":
    install = f"{{rest[0][:12]}}-{{rest[1]}}"
    marker = root / ("install-" + install)
    if not marker.exists():
        marker.write_text("", encoding="utf-8")
        job = "prep-" + install
        (jobs / job).write_text(
            json.dumps({{"run": os.environ["XT_RUN_ID"], "state": "done", "out": ""}}),
            encoding="utf-8",
        )
    print(install)
elif cmd == "submit":
    job = "job-" + uuid.uuid4().hex[:8]
    (jobs / job).write_text(
        json.dumps({{"run": os.environ["XT_RUN_ID"], "state": "running", "out": rest[1]}}),
        encoding="utf-8",
    )
    print(job)
elif cmd == "status":
    print(json.loads((jobs / rest[0]).read_text(encoding="utf-8"))["state"])
elif cmd == "fetch":
    out = Path(json.loads((jobs / rest[0]).read_text(encoding="utf-8"))["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "outcomes.tsv").write_text(
        "WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n",
        encoding="utf-8",
    )
elif cmd == "list":
    for p in sorted(jobs.iterdir()):
        if json.loads(p.read_text(encoding="utf-8"))["run"] == os.environ["XT_RUN_ID"]:
            print(p.name)
else:
    sys.exit(2)
"""


@pytest.fixture(scope="module")
def xr():
    return load_xr()


@pytest.fixture
def fake(tmp_path):
    d = tmp_path / "fake"
    d.mkdir()
    exe = d / "fake-runner"
    exe.write_text(FAKE_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def write_run_json(run, runners, cycle=1, approval="per-cycle"):
    run.mkdir(parents=True, exist_ok=True)
    describe = {name: {"approval": approval} for name in runners}
    data = {
        "schema_version": 2,
        "run": RUN_NAME,
        "head": HEAD,
        "status": {"cycle": cycle, "phase": "testing", "wave": 1},
        "runners": runners,
        "describe": describe,
    }
    (run / "run.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_envelope(run, cycle=1, runner="alpha", tester=4, orch=4, at_once=2):
    cdir = run / f"c{cycle}"
    cdir.mkdir(parents=True, exist_ok=True)
    env_path = cdir / "envelope.json"
    if env_path.exists():
        data = json.loads(env_path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": 2, "runners": {}}
    data["runners"][runner] = {
        "approved": tester + orch,
        "walltime": "04:00:00",
        "at_once": at_once,
        "tester_share": tester,
        "orch_share": orch,
        "tester_used": 0,
        "orch_used": 0,
    }
    env_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def make_run(
    tmp_path,
    fake,
    tester=4,
    orch=4,
    at_once=2,
    envelope=True,
    approval="per-cycle",
    name="run",
):
    run = tmp_path / name
    write_run_json(run, {"alpha": [str(fake), "--arch", "gfx942"]}, approval=approval)
    if envelope:
        write_envelope(
            run, cycle=1, runner="alpha", tester=tester, orch=orch, at_once=at_once
        )
    return run


def calls(fake):
    p = fake.parent / "calls.log"
    return (
        [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
        if p.exists()
        else []
    )


def counters(run, cycle=1, runner="alpha"):
    data = json.loads((run / f"c{cycle}" / "envelope.json").read_text(encoding="utf-8"))
    row = data["runners"][runner]
    return row["tester_used"], row["orch_used"]


def read_job(run, job, cycle=1):
    return json.loads(
        (run / f"c{cycle}" / "jobs" / job / "job.json").read_text(encoding="utf-8")
    )


def submit(xr, run, share="tester", out=None, now=NOW, cycle=None):
    out = out or run / "c1" / "out"
    argv = ["submit", str(run), "alpha", "--share", share]
    if now is not None:
        argv += ["--now", now]
    if cycle is not None:
        argv += ["--cycle", str(cycle)]
    argv += ["--", "inst", str(out), "WB_HKP:pat", "--env", "K=V", "--timeout", "30"]
    return xr.main(argv)


def test_runner_gets_registered_argv_and_run_id(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()
    assert job.startswith("job-")
    (call,) = calls(fake)
    assert call["argv"] == [
        "--arch",
        "gfx942",
        "submit",
        "inst",
        str(run / "c1" / "out"),
        "WB_HKP:pat",
        "--env",
        "K=V",
        "--timeout",
        "30",
    ]
    assert call["run_id"] == RUN_NAME


def test_global_options_accepted_before_and_after_subcommand(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    write_envelope(run, cycle=2, runner="alpha")
    assert (
        xr.main(
            [
                "--cycle",
                "2",
                "--now",
                NOW,
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(run / "c2" / "out"),
                "WB_HKP",
            ]
        )
        == 0
    )
    job = capsys.readouterr().out.strip()
    meta = read_job(run, job, cycle=2)
    assert meta["submitted"] == NOW
    assert counters(run, cycle=2) == (1, 0)


def test_list_is_scoped_to_run_id(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    (fake.parent / "jobs").mkdir()
    (fake.parent / "jobs" / "foreign-1").write_text(
        json.dumps({"run": "another-run", "state": "running", "out": "x"}),
        encoding="utf-8",
    )
    assert submit(xr, run) == 0
    mine = capsys.readouterr().out.strip()
    assert xr.main(["list", str(run), "alpha"]) == 0
    assert capsys.readouterr().out.split() == [mine]


def test_submit_records_job_json_and_lanes(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--now",
                NOW,
                "--",
                "inst",
                str(run / "c1" / "out"),
                str(run / "lanes" / "BB_Ops_Spatial"),
                f"{run / 'lanes' / 'WB_HKP'}:Suite.Case",
                "--timeout",
                "30",
            ]
        )
        == 0
    )
    job = capsys.readouterr().out.strip()
    meta = read_job(run, job)
    assert meta == {
        "schema_version": 2,
        "runner": "alpha",
        "share": "tester",
        "state": "submitted",
        "submitted": NOW,
        "out": str(run / "c1" / "out"),
        "lanes": ["BB_Ops_Spatial", "WB_HKP"],
    }


def test_refuses_past_share_and_counts_each_share_alone(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=1, orch=1, at_once=5)
    assert submit(xr, run, out=run / "c1" / "out-1") == 0
    capsys.readouterr()
    assert submit(xr, run, out=run / "c1" / "out-2") == 1
    err = capsys.readouterr().err
    assert err.startswith(
        "xt_runner.py submit: refused: alpha has used 1 of 1 tester jobs allowed for cycle 1"
    )
    assert counters(run) == (1, 0)
    assert len(calls(fake)) == 1
    assert submit(xr, run, share="orchestrator", out=run / "c1" / "out-3") == 0
    assert submit(xr, run, share="orchestrator", out=run / "c1" / "out-4") == 1
    assert counters(run) == (1, 1)


def test_refuses_at_jobs_at_once_with_retry_after(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=4, at_once=1)
    assert submit(xr, run, out=run / "c1" / "out-1") == 0
    job = capsys.readouterr().out.strip()
    assert submit(xr, run, out=run / "c1" / "out-2") == 1
    cap = capsys.readouterr()
    assert cap.out == "retry-after: 2026-01-01T10:05:00Z\n"
    assert cap.err.startswith(
        "xt_runner.py submit: refused: alpha already has 1 unfinished job(s) (limit 1 at once); "
        "retry after 2026-01-01T10:05:00Z"
    )
    assert counters(run) == (1, 0)
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": "x"}), encoding="utf-8"
    )
    assert submit(xr, run, out=run / "c1" / "out-3") == 0
    assert counters(run) == (2, 0)


def test_approval_none_runner_allowed_without_envelope(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, envelope=False)
    assert submit(xr, run) == 1
    assert "needs an approved envelope" in capsys.readouterr().err
    assert calls(fake) == []

    free = make_run(tmp_path, fake, envelope=False, approval="none", name="free")
    assert submit(xr, free) == 0
    job = capsys.readouterr().out.strip()
    assert (free / "c1" / "jobs" / job / "job.json").exists()
    assert not (free / "c1" / "envelope.json").exists()


def prepare(xr, run, share="orchestrator"):
    return xr.main(
        ["prepare", str(run), "alpha", "--share", share, "0123456789abcdef", "default"]
    )


def test_prepare_records_newly_listed_jobs_and_is_idempotent(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, at_once=1)
    assert prepare(xr, run) == 0
    assert capsys.readouterr().out.split() == ["0123456789ab-default"]
    meta = read_job(run, "prep-0123456789ab-default")
    assert meta["runner"] == "alpha"
    assert meta["share"] == "orchestrator"
    assert meta["state"] == "submitted"
    assert meta["lanes"] == []
    assert counters(run) == (0, 1)

    assert xr.main(["reconcile", str(run), "alpha"]) == 0
    assert capsys.readouterr().out == "ok\n"

    assert prepare(xr, run) == 0
    assert counters(run) == (0, 1)


def test_failing_prepare_records_and_counts_new_jobs(xr, tmp_path, capsys):
    bad = tmp_path / "bad-runner"
    bad.write_text(
        """#!/bin/sh
root=$(dirname "$0")
case "$3" in
  prepare)
    touch "$root/prepared"
    echo half-made > "$root/job-x"
    echo "prepare broke" >&2
    exit 1;;
  list)
    if [ -f "$root/prepared" ] && [ -f "$root/list-fails" ]; then echo "list broke" >&2; exit 1; fi
    ls "$root" | grep '^job-' | sed 's/$/ running/';;
  *) exit 2;;
esac
""",
        encoding="utf-8",
    )
    bad.chmod(0o755)
    run = tmp_path / "run"
    write_run_json(run, {"alpha": [str(bad), "--arch", "gfx942"]})
    write_envelope(run)
    assert prepare(xr, run) == 1
    assert "runner alpha prepare exited 1" in capsys.readouterr().err
    meta = read_job(run, "job-x")
    assert (meta["runner"], meta["share"], meta["state"]) == (
        "alpha",
        "orchestrator",
        "running",
    )
    assert counters(run) == (0, 1)

    (tmp_path / "prepared").unlink()
    (tmp_path / "job-x").unlink()
    (tmp_path / "list-fails").write_text("", encoding="utf-8")
    run2 = tmp_path / "run2"
    write_run_json(run2, {"alpha": [str(bad), "--arch", "gfx942"]})
    write_envelope(run2)
    assert prepare(xr, run2) == 1
    assert counters(run2) == (0, 1)
    assert list((run2 / "c1" / "jobs").glob("*/job.json")) == []


def test_failing_submit_counts_against_share(xr, tmp_path, capsys):
    bad = tmp_path / "bad-submit"
    bad.write_text("#!/bin/sh\necho boom >&2\nexit 3\n", encoding="utf-8")
    bad.chmod(0o755)
    run = tmp_path / "run"
    write_run_json(run, {"alpha": [str(bad)]})
    write_envelope(run)
    assert submit(xr, run) == 1
    assert "runner alpha submit exited 3: boom" in capsys.readouterr().err
    assert counters(run) == (1, 0)
    assert list((run / "c1" / "jobs").glob("*/job.json")) == []


def test_fetch_validates_outcomes_and_summarizes_skip_error(xr, tmp_path, fake, capsys):
    rich_runner = FAKE_RUNNER.replace(
        '"WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"',
        '"WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog1\\n'
        "WB_HKP/test_s\\thead\\tgfx942\\tasan\\tSKIP\\t0.0\\tlog2\\n"
        'WB_HKP/build\\thead\\tgfx942\\tdefault\\tERROR\\t0.0\\tlog3\\n"',
    )
    fake.write_text(rich_runner, encoding="utf-8")
    run = make_run(tmp_path, fake)
    out = tmp_path / "evidence-out"
    assert submit(xr, run, out=out) == 0
    job = capsys.readouterr().out.strip()
    # Mark job as failed on the runner side; fetch still exits 0 when valid outcomes.tsv exists.
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "failed", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    stdout = capsys.readouterr().out
    assert "outcomes: 3\n" in stdout
    assert "skipped: WB_HKP/test_s gfx942 asan log2\n" in stdout
    assert "errored: WB_HKP/build gfx942 default log3\n" in stdout
    assert read_job(run, job)["state"] == "fetched"
    assert (run / "c1" / "jobs" / job / "outcomes.tsv").read_text(encoding="utf-8") == (
        out / "outcomes.tsv"
    ).read_text(encoding="utf-8")


def test_status_and_refresh_live_never_downgrade_fetched(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=4, at_once=2)
    out = tmp_path / "evidence-out"
    assert submit(xr, run, out=out) == 0
    job = capsys.readouterr().out.strip()
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    capsys.readouterr()
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out == "done\n"
    assert read_job(run, job)["state"] == "fetched"
    # Subsequent submit triggers refresh_live; fetched job remains fetched.
    assert submit(xr, run, out=tmp_path / "evidence-out-2") == 0
    assert read_job(run, job)["state"] == "fetched"


def test_fetch_rejects_empty_malformed_and_missing_outcomes(xr, tmp_path, fake, capsys):
    for replacement, msg in [
        ('""', "empty"),
        ('"bad-row\\n"', "want 7"),
        ('"bad_test\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"', "<lane>/<name>"),
        (
            '"WB_HKP/x\\thead\\tgfx942\\tdefault\\tUNKNOWN\\t0.1\\tlog\\n"',
            "bad outcome",
        ),
    ]:
        bad_dir = tmp_path / f"dir-{msg.replace('/', '_')}"
        bad_dir.mkdir()
        bad_exe = bad_dir / "exe"
        bad_exe.write_text(
            FAKE_RUNNER.replace(
                '"WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"',
                replacement,
            ),
            encoding="utf-8",
        )
        bad_exe.chmod(0o755)
        run = make_run(tmp_path, bad_exe, name=f"run-{msg.replace('/', '_')}")
        out = tmp_path / f"out-{msg.replace('/', '_')}"
        assert submit(xr, run, out=out) == 0
        job = capsys.readouterr().out.strip()
        (bad_dir / "jobs" / job).write_text(
            json.dumps({"run": RUN_NAME, "state": "done", "out": str(out)}),
            encoding="utf-8",
        )
        assert xr.main(["fetch", str(run), "alpha", job]) == 1
        assert msg in capsys.readouterr().err
        assert read_job(run, job)["state"] != "fetched"

    no_out_dir = tmp_path / "no-out-dir"
    no_out_dir.mkdir()
    no_out = no_out_dir / "no-out-exe"
    no_out.write_text(
        FAKE_RUNNER.replace(
            '    (out / "outcomes.tsv").write_text(\n'
            '        "WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n",\n'
            '        encoding="utf-8",\n'
            "    )",
            "    pass",
        ),
        encoding="utf-8",
    )
    no_out.chmod(0o755)
    run_missing = make_run(tmp_path, no_out, name="run-missing")
    out_missing = tmp_path / "out-missing"
    assert submit(xr, run_missing, out=out_missing) == 0
    job = capsys.readouterr().out.strip()
    (no_out_dir / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": str(out_missing)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run_missing), "alpha", job]) == 1
    assert "not found after fetch" in capsys.readouterr().err
    assert read_job(run_missing, job)["state"] != "fetched"


def test_status_and_fetch_reject_foreign_runner_job(xr, tmp_path, fake, capsys):
    run = tmp_path / "run"
    write_run_json(
        run,
        {
            "alpha": [str(fake), "--arch", "gfx942"],
            "beta": [str(fake), "--arch", "gfx942"],
        },
    )
    write_envelope(run, runner="alpha")
    write_envelope(run, runner="beta")
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()
    capsys.readouterr()
    for cmd in ("status", "fetch"):
        assert xr.main([cmd, str(run), "beta", job]) == 1
        err = capsys.readouterr().err.strip()
        assert err.startswith(f"xt_runner.py {cmd}: ")
        assert "belongs to runner 'alpha', not 'beta'" in err
    assert read_job(run, job)["state"] == "submitted"


def test_describe_record_locks_run_json_and_preserves_limits(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, approval="none")
    assert xr.main(["describe", str(run), "alpha", "--record"]) == 0
    out = capsys.readouterr().out
    assert "limits: jobs-at-once=2 walltime=04:00:00" in out
    data = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert data["describe"]["alpha"] == {
        "arch": "gfx942",
        "variants": "default,asan",
        "approval": "per-cycle",
        "limits": "jobs-at-once=2 walltime=04:00:00",
        "latency": "async",
    }


def test_reconcile_reports_unlisted_unreported_and_unfetched(
    xr, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    out = tmp_path / "out"
    assert submit(xr, run, out=out) == 0
    j1 = capsys.readouterr().out.strip()
    # Unfetched tester job appears in reconcile (exit 0).
    assert xr.main(["reconcile", str(run), "alpha"]) == 0
    cap = capsys.readouterr().out
    assert f"unfetched: {j1} lanes=WB_HKP out={out}" in cap
    assert (run / "c1" / "gate" / "reconcile-alpha.txt").read_text(
        encoding="utf-8"
    ) == cap

    # Fetch j1, then remove j1 from runner list -> unreported (exit 0).
    (fake.parent / "jobs" / j1).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", j1]) == 0
    capsys.readouterr()
    (fake.parent / "jobs" / j1).unlink()
    assert xr.main(["reconcile", str(run), "alpha"]) == 0
    assert capsys.readouterr().out == f"unreported: {j1}\n"

    # Foreign job in runner list -> unlisted (exit 1).
    (fake.parent / "jobs" / "j-rogue").write_text(
        json.dumps({"run": RUN_NAME, "state": "running", "out": ""}), encoding="utf-8"
    )
    assert xr.main(["reconcile", str(run), "alpha"]) == 1
    cap = capsys.readouterr()
    assert "unlisted: j-rogue\n" in cap.out
    assert "not submitted through xt_runner.py" in cap.err


def test_cross_cycle_job_lookup_and_at_once(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, at_once=1)
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()

    # Advance to cycle 2.
    data = json.loads((run / "run.json").read_text(encoding="utf-8"))
    data["status"]["cycle"] = 2
    (run / "run.json").write_text(json.dumps(data), encoding="utf-8")
    write_envelope(run, cycle=2, at_once=1)

    assert submit(xr, run, out=tmp_path / "out-c2") == 1
    cap = capsys.readouterr()
    assert "retry-after:" in cap.out
    assert "already has 1 unfinished job(s) (limit 1 at once)" in cap.err

    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": str(run / "c1" / "out")}),
        encoding="utf-8",
    )
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out == "done\n"
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    assert read_job(run, job, cycle=1)["state"] == "fetched"
    assert submit(xr, run, out=tmp_path / "out-c2") == 0
    assert counters(run, cycle=2) == (1, 0)


def _submit_in_child(xr, run, idx, barrier, results):
    barrier.wait()
    results.put(submit(xr, run, out=run / "c1" / f"out-{idx}"))


def test_two_processes_never_exceed_share(xr, tmp_path, fake):
    run = make_run(tmp_path, fake, tester=2, orch=0, at_once=99)
    ctx = multiprocessing.get_context("fork")
    n = 4
    barrier, results = ctx.Barrier(n), ctx.Queue()
    procs = [
        ctx.Process(target=_submit_in_child, args=(xr, run, i, barrier, results))
        for i in range(n)
    ]
    for p in procs:
        p.start()
    codes = sorted(results.get(timeout=60) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert codes == [0, 0, 1, 1]
    assert counters(run) == (2, 0)
    assert len([d for d in (run / "c1" / "jobs").iterdir() if d.is_dir()]) == 2


SLOW_RUNNER = f"""#!{sys.executable}
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
args = sys.argv[1:]
arch, cmd = args[1], args[2]
if cmd == "submit":
    if arch == "gfx942":
        (root / "started").write_text("x", encoding="utf-8")
        (root / "go").read_text(encoding="utf-8")
    print("job-" + arch)
elif cmd == "list":
    pass
else:
    sys.exit(2)
"""


def _read_fifo(path, box):
    box.append(Path(path).read_text(encoding="utf-8"))


def test_two_runners_never_overwrite_envelope_counters(xr, tmp_path):
    exe = tmp_path / "slow-runner"
    exe.write_text(SLOW_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    os.mkfifo(tmp_path / "started")
    os.mkfifo(tmp_path / "go")
    run = tmp_path / "run"
    write_run_json(
        run,
        {
            "alpha": [str(exe), "--arch", "gfx942"],
            "beta": [str(exe), "--arch", "gfx950"],
        },
    )
    write_envelope(run, runner="alpha")
    write_envelope(run, runner="beta")

    def submit_argv(runner):
        return [
            "submit",
            str(run),
            runner,
            "--share",
            "tester",
            "--now",
            NOW,
            "--",
            "inst",
            str(run / "c1" / f"out-{runner}"),
            "WB_HKP",
        ]

    slow = subprocess.Popen(
        [sys.executable, str(SCRIPTS / "xt_runner.py"), *submit_argv("alpha")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        box = []
        reader = threading.Thread(target=_read_fifo, args=(tmp_path / "started", box))
        reader.daemon = True
        reader.start()
        reader.join(60)
        assert not reader.is_alive(), "alpha never reached its runner call"
        assert xr.main(submit_argv("beta")) == 0
        (tmp_path / "go").write_text("x", encoding="utf-8")
        _, err = slow.communicate(timeout=60)
    finally:
        slow.kill()
    assert slow.returncode == 0, err
    assert counters(run, runner="alpha") == (1, 0)
    assert counters(run, runner="beta") == (1, 0)


def _record_describe_in_child(xr, run, runner, barrier, results):
    barrier.wait()
    results.put(xr.main(["describe", str(run), runner, "--record"]))


def test_describe_record_lock_run_contention(xr, tmp_path, fake):
    exe_b = tmp_path / "fake-b"
    exe_b.write_text(
        FAKE_RUNNER.replace('--arch", "gfx942"', '--arch", "gfx950"').replace(
            "arch: gfx942", "arch: gfx950"
        ),
        encoding="utf-8",
    )
    exe_b.chmod(0o755)
    run = tmp_path / "run"
    write_run_json(
        run,
        {
            "alpha": [str(fake), "--arch", "gfx942"],
            "beta": [str(exe_b), "--arch", "gfx950"],
        },
        approval="none",
    )
    ctx = multiprocessing.get_context("fork")
    barrier, results = ctx.Barrier(2), ctx.Queue()
    p1 = ctx.Process(
        target=_record_describe_in_child, args=(xr, run, "alpha", barrier, results)
    )
    p2 = ctx.Process(
        target=_record_describe_in_child, args=(xr, run, "beta", barrier, results)
    )
    p1.start()
    p2.start()
    codes = sorted(results.get(timeout=60) for _ in (p1, p2))
    p1.join(timeout=60)
    p2.join(timeout=60)
    assert codes == [0, 0]
    data = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert data["describe"]["alpha"]["arch"] == "gfx942"
    assert data["describe"]["beta"]["arch"] == "gfx950"


STATUS_SYNC_RUNNER = f"""#!{sys.executable}
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
args = sys.argv[1:]
cmd = args[0]


def log(event):
    with (root / "events.log").open("a", encoding="utf-8") as fh:
        fh.write(event + "\\n")


if cmd == "submit":
    (root / "out.txt").write_text(args[2], encoding="utf-8")
    print("job-sync")
elif cmd == "status":
    log("status-enter")
    if not (root / "status-synced").exists():
        (root / "status-synced").write_text("1", encoding="utf-8")
        (root / "started").write_text("x", encoding="utf-8")
        (root / "go").read_text(encoding="utf-8")
    log("status-exit")
    print("done")
elif cmd == "fetch":
    log("fetch-enter")
    out = Path((root / "out.txt").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "outcomes.tsv").write_text(
        "WB_HKP/Probe.A\\tdeadbeef\\tgfx942\\tdefault\\tPASS\\t0.1\\tlogs/a.log\\n",
        encoding="utf-8",
    )
elif cmd == "list":
    print("job-sync\\tdone")
else:
    sys.exit(2)
"""


def test_concurrent_cross_cycle_status_and_fetch_uses_run_lock(xr, tmp_path):
    exe = tmp_path / "sync-runner"
    exe.write_text(STATUS_SYNC_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    os.mkfifo(tmp_path / "started")
    os.mkfifo(tmp_path / "go")
    run = tmp_path / "run"
    write_run_json(run, {"alpha": [str(exe)]}, cycle=1)
    write_envelope(run, cycle=1, runner="alpha")
    assert submit(xr, run, out=run / "c1" / "out") == 0

    # Advance run.json to cycle 2 while the job lives in c1/jobs/job-sync.
    data = json.loads((run / "run.json").read_text(encoding="utf-8"))
    data["status"]["cycle"] = 2
    (run / "run.json").write_text(json.dumps(data), encoding="utf-8")

    status_proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS / "xt_runner.py"),
            "status",
            str(run),
            "alpha",
            "job-sync",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    fetching = None
    try:
        box = []
        reader = threading.Thread(target=_read_fifo, args=(tmp_path / "started", box))
        reader.daemon = True
        reader.start()
        reader.join(60)
        assert not reader.is_alive(), "status never reached its runner call"

        fetching = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPTS / "xt_runner.py"),
                "fetch",
                str(run),
                "alpha",
                "job-sync",
                "--cycle",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Give fetch a window to race if cross-cycle locking were absent; under the
        # run-wide runner lock it must wait until status releases the lock.
        time.sleep(0.2)
        assert fetching.poll() is None, "fetch did not block behind cross-cycle status"
        (tmp_path / "go").write_text("x", encoding="utf-8")
        status_out, status_err = status_proc.communicate(timeout=60)
        _, fetch_err = fetching.communicate(timeout=60)
    finally:
        status_proc.kill()
        if fetching is not None:
            fetching.kill()

    assert status_proc.returncode == 0, status_err
    assert fetching.returncode == 0, fetch_err
    assert status_out.strip() == "done"
    assert read_job(run, "job-sync", cycle=1)["state"] == "fetched"
    assert (run / ".lock-runner-alpha").exists()
    events = (tmp_path / "events.log").read_text(encoding="utf-8").splitlines()
    assert events == [
        "status-enter",
        "status-exit",
        "status-enter",
        "status-exit",
        "fetch-enter",
    ]


TAB_RUNNER = f"""#!{sys.executable}
import sys

cmd = sys.argv[1]
if cmd == "submit":
    print("job-1\\trunning")
elif cmd == "list":
    print("job-1\\trunning")
    print("job-2\\tdone")
else:
    sys.exit(2)
"""


def test_tab_separated_runner_output_in_parse_submit_and_reconcile(
    xr, tmp_path, capsys
):
    assert xr.parse_runner_list("job-1\trunning\njob-2\tdone\n") == [
        ("job-1", "running"),
        ("job-2", "done"),
    ]
    exe = tmp_path / "tab-runner"
    exe.write_text(TAB_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run = tmp_path / "run"
    write_run_json(run, {"alpha": [str(exe)]}, approval="none")

    out = tmp_path / "out"
    assert submit(xr, run, out=out) == 0
    assert capsys.readouterr().out.strip() == "job-1\trunning"
    assert read_job(run, "job-1")["state"] == "submitted"

    assert xr.main(["reconcile", str(run), "alpha"]) == 1
    cap = capsys.readouterr()
    assert "unlisted: job-2\n" in cap.out
    assert f"unfetched: job-1 lanes=WB_HKP out={out}" in cap.out


def test_context_validation_errors(xr, tmp_path, capsys):
    run = tmp_path / "run"
    write_run_json(
        run,
        {
            "alpha": [str(tmp_path / "missing-runner")],
            "empty": [],
        },
    )
    capsys.readouterr()

    assert xr.main(["describe", str(run), "nope"]) == 1
    assert "is not registered in run.json" in capsys.readouterr().err

    assert xr.main(["describe", str(run), "empty"]) == 1
    assert "has invalid argv in run.json" in capsys.readouterr().err

    assert xr.main(["describe", str(run), "alpha"]) == 1
    assert "cannot run" in capsys.readouterr().err


EMPTY_SUBMIT_RUNNER = f"""#!{sys.executable}
import sys

if sys.argv[1] == "submit":
    print("   ")
else:
    sys.exit(2)
"""


def test_submit_validation_errors(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    capsys.readouterr()
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(tmp_path / "out"),
            ]
        )
        == 1
    )
    assert "want `-- <install-id>" in capsys.readouterr().err

    exe = tmp_path / "empty-submit-runner"
    exe.write_text(EMPTY_SUBMIT_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run2 = tmp_path / "run2"
    write_run_json(run2, {"alpha": [str(exe)]}, approval="none")
    assert (
        xr.main(
            [
                "submit",
                str(run2),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(tmp_path / "out"),
                "WB_HKP",
            ]
        )
        == 1
    )
    assert "runner printed no job id" in capsys.readouterr().err


FAIL_FETCH_RUNNER = f"""#!{sys.executable}
import sys

cmd = sys.argv[1]
if cmd == "submit":
    print("job-failfetch")
elif cmd == "status":
    print("done")
elif cmd == "fetch":
    print("fetch failed", file=sys.stderr)
    sys.exit(2)
else:
    sys.exit(2)
"""


def test_fetch_failure_and_prepare_without_out(xr, tmp_path, fake, capsys):
    exe = tmp_path / "fail-fetch-runner"
    exe.write_text(FAIL_FETCH_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run_fail = tmp_path / "run-fail"
    write_run_json(run_fail, {"alpha": [str(exe)]}, approval="none")
    assert submit(xr, run_fail, out=tmp_path / "out") == 0
    capsys.readouterr()

    assert xr.main(["fetch", str(run_fail), "alpha", "job-failfetch"]) == 1
    assert "exited 2" in capsys.readouterr().err
    assert read_job(run_fail, "job-failfetch")["state"] == "submitted"

    run_prep = make_run(tmp_path, fake, name="run-prep")
    assert (
        xr.main(
            [
                "prepare",
                str(run_prep),
                "alpha",
                "--share",
                "tester",
                HEAD,
                "default",
                "--now",
                NOW,
            ]
        )
        == 0
    )
    capsys.readouterr()
    prep_job = f"prep-{HEAD[:12]}-default"
    assert read_job(run_prep, prep_job)["out"] == ""
    assert xr.main(["fetch", str(run_prep), "alpha", prep_job]) == 0
    assert read_job(run_prep, prep_job)["state"] == "fetched"


FAIL_STATUS_RUNNER = f"""#!{sys.executable}
import sys

cmd = sys.argv[1]
if cmd == "submit":
    print("job-live")
elif cmd == "status":
    sys.exit(3)
else:
    sys.exit(2)
"""


def test_refresh_live_tolerates_nonzero_status(xr, tmp_path):
    exe = tmp_path / "fail-status-runner"
    exe.write_text(FAIL_STATUS_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run = tmp_path / "run"
    write_run_json(run, {"alpha": [str(exe)]}, approval="none")
    assert submit(xr, run, out=tmp_path / "out") == 0
    assert read_job(run, "job-live")["state"] == "submitted"

    ctx = xr.Context(run, "alpha")
    assert xr.refresh_live(ctx) == 1
    assert read_job(run, "job-live")["state"] == "submitted"


def test_describe_record_preserves_resources_and_gpu_sharing(
    xr, tmp_path, fake, capsys
):
    rich_describe = FAKE_RUNNER.replace(
        '    print("latency: async")\n',
        '    print("latency: async")\n'
        '    print("resources: 1 local GPU (device 0), exclusive")\n'
        '    print("gpu-sharing: shared")\n',
    )
    fake.write_text(rich_describe, encoding="utf-8")
    run = make_run(tmp_path, fake, approval="none")
    assert xr.main(["describe", str(run), "alpha", "--record"]) == 0
    capsys.readouterr()
    data = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert data["describe"]["alpha"]["resources"] == "1 local GPU (device 0), exclusive"
    assert data["describe"]["alpha"]["gpu-sharing"] == "shared"


def test_fetch_refuses_non_terminal_and_persists_state(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    out = tmp_path / "out"
    assert submit(xr, run, out=out) == 0
    job = capsys.readouterr().out.strip()

    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "queued", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 1
    assert "is still queued" in capsys.readouterr().err
    assert read_job(run, job)["state"] == "queued"
    assert not any(c["argv"][2] == "fetch" for c in calls(fake))

    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "running", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 1
    assert "is still running" in capsys.readouterr().err
    assert read_job(run, job)["state"] == "running"

    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "bogus", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 1
    assert "invalid runner status" in capsys.readouterr().err


def test_fetch_emits_device_access_error_bounded_and_safe(xr, tmp_path, fake, capsys):
    secret = tmp_path / "secret.log"
    secret.write_text("no ROCm-capable device\n", encoding="utf-8")

    runner_code = FAKE_RUNNER.replace(
        '"WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"',
        '"WB_HKP/err_direct\\thead\\tgfx942\\tdefault\\tERROR\\t0.0\\tlogs/direct.log\\n'
        "WB_HKP/err_tail\\thead\\tgfx942\\tdefault\\tERROR\\t0.0\\tlogs/tail.log\\n"
        "WB_HKP/err_missing\\thead\\tgfx942\\tdefault\\tERROR\\t0.0\\tlogs/missing.log\\n"
        'WB_HKP/err_trav\\thead\\tgfx942\\tdefault\\tERROR\\t0.0\\t../secret.log\\n"',
    )
    fake.write_text(runner_code, encoding="utf-8")
    run = make_run(tmp_path, fake)
    out = tmp_path / "out-dae"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "direct.log").write_text(
        "no HIP device visible (hipErrorNoDevice)\n", encoding="utf-8"
    )
    (out / "logs" / "tail.log").write_text(
        ("x" * 150000) + "\nhipGetDeviceCount failed: hipErrorNoDevice\n",
        encoding="utf-8",
    )
    assert submit(xr, run, out=out) == 0
    job = capsys.readouterr().out.strip()
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": str(out)}),
        encoding="utf-8",
    )
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    stdout = capsys.readouterr().out
    assert (
        "device-access-error: WB_HKP/err_direct gfx942 default logs/direct.log\n"
        in stdout
    )
    assert (
        "device-access-error: WB_HKP/err_tail gfx942 default logs/tail.log\n" in stdout
    )
    assert "err_missing" in stdout
    assert "device-access-error: WB_HKP/err_missing" not in stdout
    assert "device-access-error: WB_HKP/err_trav" not in stdout


def test_submit_path_guards_and_duplicate_out(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=4, at_once=4)
    lane = run / "lanes" / "WB_HKP"
    lane.mkdir(parents=True, exist_ok=True)

    # out-dir == lane-dir
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(lane),
                str(lane),
            ]
        )
        == 1
    )
    assert "must not overlap lane-dir" in capsys.readouterr().err

    # out-dir inside lane-dir
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(lane / "sub" / "out"),
                f"{lane}:Filter.A",
            ]
        )
        == 1
    )
    assert "must not overlap lane-dir" in capsys.readouterr().err

    # empty out-dir
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                "",
                str(lane),
            ]
        )
        == 1
    )
    assert "must not be empty" in capsys.readouterr().err

    # out-dir enclosing lane-dir
    assert (
        xr.main(
            [
                "submit",
                str(run),
                "alpha",
                "--share",
                "tester",
                "--",
                "inst",
                str(lane.parent),
                str(lane),
            ]
        )
        == 1
    )
    assert "must not overlap lane-dir" in capsys.readouterr().err

    # out-dir with existing outcomes.tsv or lanes/
    used_outcomes = tmp_path / "used-outcomes"
    used_outcomes.mkdir()
    (used_outcomes / "outcomes.tsv").write_text("", encoding="utf-8")
    assert submit(xr, run, out=used_outcomes) == 1
    assert "already contains outcomes.tsv or lanes/" in capsys.readouterr().err

    used_lanes = tmp_path / "used-lanes"
    (used_lanes / "lanes").mkdir(parents=True)
    assert submit(xr, run, out=used_lanes) == 1
    assert "already contains outcomes.tsv or lanes/" in capsys.readouterr().err
    assert calls(fake) == []

    # Duplicate out-dir across jobs
    dup_out = tmp_path / "dup-out"
    assert submit(xr, run, out=dup_out) == 0
    capsys.readouterr()
    assert submit(xr, run, out=dup_out) == 1
    assert "already used by job" in capsys.readouterr().err
    assert counters(run) == (1, 0)


CHECK_RUNNER = f"""#!{sys.executable}
import json, os, sys, uuid
from pathlib import Path

root = Path(__file__).resolve().parent
cfg = json.loads((root / "cfg.json").read_text(encoding="utf-8"))
cmd = sys.argv[1]
jobs = root / "jobs"
jobs.mkdir(exist_ok=True)

if cmd == "describe":
    print(f"arch: {{cfg['arch']}}")
    print("variants: default")
    print(f"approval: {{cfg.get('approval', 'per-cycle')}}")
    print(f"limits: jobs-at-once={{cfg.get('at_once', 2)}} walltime=01:00:00")
    print(f"latency: {{cfg.get('latency', 'async')}}")
    if cfg.get("resources"):
        print(f"resources: {{cfg['resources']}}")
    if cfg.get("gpu_sharing"):
        print(f"gpu-sharing: {{cfg['gpu_sharing']}}")
elif cmd == "submit":
    out = sys.argv[3]
    job = "job-" + uuid.uuid4().hex[:8]
    idx = len(list(jobs.iterdir()))
    (jobs / job).write_text(
        json.dumps({{
            "run": os.environ["XT_RUN_ID"],
            "out": out,
            "polls": 0,
            "idx": idx,
        }}),
        encoding="utf-8",
    )
    print(job)
elif cmd == "status":
    p = jobs / sys.argv[2]
    data = json.loads(p.read_text(encoding="utf-8"))
    data["polls"] += 1
    p.write_text(json.dumps(data), encoding="utf-8")
    done_poll = int(cfg.get("done_after_polls", 2))
    if cfg.get("fast_finish"):
        print("done")
    elif data["polls"] >= done_poll:
        print("done")
    else:
        print("running")
elif cmd == "fetch":
    p = jobs / sys.argv[2]
    data = json.loads(p.read_text(encoding="utf-8"))
    done_poll = int(cfg.get("done_after_polls", 2))
    if cfg.get("race_finish_on_early_fetch") and data["polls"] == 1:
        data["polls"] = done_poll
        p.write_text(json.dumps(data), encoding="utf-8")
    elif not cfg.get("fast_finish") and data["polls"] < done_poll:
        if cfg.get("buggy_early_fetch"):
            out = Path(data["out"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "outcomes.tsv").write_text(
                "SMOKE/partial\\th\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog.txt\\n",
                encoding="utf-8",
            )
            sys.exit(0)
        print("still running", file=sys.stderr)
        sys.exit(1)
    idx = data["idx"]
    if idx in cfg.get("fail_fetch_indices", []):
        print("forced fetch failure", file=sys.stderr)
        sys.exit(2)
    out = Path(data["out"])
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if cfg["arch"] == "host":
        (out / "logs" / "py.log").write_text("import ok\\n", encoding="utf-8")
        (out / "outcomes.tsv").write_text(
            "SMOKE/test_python_import\\th\\thost\\tdefault\\tPASS\\t0.1\\tlogs/py.log\\n",
            encoding="utf-8",
        )
    else:
        dev_entries = cfg.get("concurrency_devices") or [
            {{"host": "h0", "pci": f"0000:0{{idx}}:00.0", "start_ms": 1000, "end_ms": 2000}}
        ]
        dev = dev_entries[min(idx - 1, len(dev_entries) - 1)] if idx > 0 else dev_entries[0]
        obs_arch = cfg.get("observed_arch", cfg["arch"])
        (out / "logs" / "smoke.log").write_text(
            f"SMOKE_DEVICE: host={{dev['host']}} pci={{dev['pci']}} arch={{obs_arch}} "
            f"gcn_arch={{obs_arch}} devices=1 start_ms={{dev['start_ms']}} end_ms={{dev['end_ms']}}\\n"
            "SMOKE_ENGINES: miopen\\n",
            encoding="utf-8",
        )
        (out / "outcomes.tsv").write_text(
            f"SMOKE/Smoke.DeviceListLoadedEngines\\th\\t{{obs_arch}}\\tdefault\\tPASS\\t0.1\\tlogs/smoke.log\\n",
            encoding="utf-8",
        )
elif cmd == "list":
    for p in sorted(jobs.iterdir()):
        if json.loads(p.read_text(encoding="utf-8"))["run"] == os.environ["XT_RUN_ID"]:
            print(p.name)
    for extra in cfg.get("leak_jobs", []):
        print(extra)
else:
    sys.exit(2)
"""


def _make_check_runner(tmp_path, name, cfg):
    rdir = tmp_path / f"r-{name}"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    exe = rdir / "runner"
    exe.write_text(CHECK_RUNNER, encoding="utf-8")
    exe.chmod(0o755)
    return exe


def test_check_happy_path_device_host_and_early_fetch(xr, tmp_path, capsys):
    # Device runner happy path + early-fetch PASS + resources warning
    exe = _make_check_runner(tmp_path, "dev", {"arch": "gfx942"})
    run = tmp_path / "run-dev"
    write_run_json(run, {"alpha": [str(exe)]})
    write_envelope(run, runner="alpha", tester=2, orch=2, at_once=2)
    assert xr.main(["check", str(run), "alpha", "--install-id", "inst"]) == 0
    out = capsys.readouterr().out
    assert "warning: describe omitted optional 'resources'" in out
    assert "early-fetch: PASS\n" in out
    assert "smoke-validate: PASS\n" in out
    assert "list-self: PASS\n" in out
    assert "list-isolation: SKIP" in out

    # Fast-finish runner -> early-fetch SKIP
    exe_fast = _make_check_runner(
        tmp_path, "fast", {"arch": "gfx942", "fast_finish": True, "resources": "1 GPU"}
    )
    run_fast = tmp_path / "run-fast"
    write_run_json(run_fast, {"alpha": [str(exe_fast)]})
    write_envelope(run_fast, runner="alpha", tester=2, orch=2, at_once=2)
    assert xr.main(["check", str(run_fast), "alpha", "--install-id", "inst"]) == 0
    out_fast = capsys.readouterr().out
    assert "early-fetch: SKIP (completed before poll)\n" in out_fast
    assert "warning: describe omitted" not in out_fast

    # Buggy early-fetch runner (still running after fetch) -> early-fetch FAIL and exit 1
    exe_bug = _make_check_runner(
        tmp_path,
        "bug",
        {"arch": "gfx942", "buggy_early_fetch": True, "done_after_polls": 3},
    )
    run_bug = tmp_path / "run-bug"
    write_run_json(run_bug, {"alpha": [str(exe_bug)]})
    write_envelope(run_bug, runner="alpha", tester=2, orch=2, at_once=2)
    assert xr.main(["check", str(run_bug), "alpha", "--install-id", "inst"]) == 1
    assert "early-fetch: FAIL" in capsys.readouterr().out

    # Conformant async runner finishing between status and early-fetch -> SKIP (not FAIL)
    exe_race = _make_check_runner(
        tmp_path,
        "race",
        {"arch": "gfx942", "race_finish_on_early_fetch": True, "resources": "1 GPU"},
    )
    run_race = tmp_path / "run-race"
    write_run_json(run_race, {"alpha": [str(exe_race)]})
    write_envelope(run_race, runner="alpha", tester=2, orch=2, at_once=2)
    assert xr.main(["check", str(run_race), "alpha", "--install-id", "inst"]) == 0
    out_race = capsys.readouterr().out
    assert "early-fetch: SKIP (completed before early-fetch check)\n" in out_race
    assert "smoke-validate: PASS\n" in out_race

    # Host runner with unrecorded approval: none
    exe_host = _make_check_runner(
        tmp_path, "host", {"arch": "host", "approval": "none", "fast_finish": True}
    )
    run_host = tmp_path / "run-host"
    write_run_json(run_host, {"host": [str(exe_host)]}, approval="per-cycle")
    assert xr.main(["check", str(run_host), "host", "--install-id", "inst"]) == 0
    assert "smoke-validate: PASS\n" in capsys.readouterr().out


def test_check_list_isolation_leak_fails(xr, tmp_path, capsys):
    exe = _make_check_runner(
        tmp_path,
        "leak",
        {"arch": "gfx942", "fast_finish": True, "leak_jobs": ["beta-1"]},
    )
    run = tmp_path / "run-leak"
    write_run_json(run, {"alpha": [str(exe)], "beta": [str(exe)]})
    write_envelope(run, runner="alpha", tester=2, orch=2, at_once=2)
    foreign_dir = run / "c1" / "jobs" / "beta-1"
    foreign_dir.mkdir(parents=True)
    (foreign_dir / "job.json").write_text(
        json.dumps({"schema_version": 2, "runner": "beta", "state": "done"}),
        encoding="utf-8",
    )
    assert xr.main(["check", str(run), "alpha", "--install-id", "inst"]) == 1
    assert (
        "list-isolation: FAIL (foreign jobs in list: beta-1)" in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "case,devs,gpu_sharing,expected_rc,expected_msg",
    [
        (
            "distinct",
            [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:02:00.0", "start_ms": 1000, "end_ms": 2000},
            ],
            None,
            0,
            "concurrency: PASS (2 jobs)",
        ),
        (
            "serial",
            [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 2000, "end_ms": 3000},
            ],
            None,
            0,
            "concurrency: WARN / INCONCLUSIVE",
        ),
        (
            "overlap-exclusive",
            [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1500, "end_ms": 2500},
            ],
            None,
            1,
            "concurrency: FAIL (overlapping execution on same GPU)",
        ),
        (
            "overlap-shared",
            [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1500, "end_ms": 2500},
            ],
            "shared",
            0,
            "concurrency: PASS (2 jobs)",
        ),
        (
            "pci-unknown",
            [
                {"host": "h0", "pci": "unknown", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "unknown", "start_ms": 1500, "end_ms": 2500},
            ],
            None,
            0,
            "concurrency: WARN / INCONCLUSIVE (PCI bus id unknown",
        ),
        (
            "overlap-plus-pci-unknown",
            [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1500, "end_ms": 2500},
                {"host": "h1", "pci": "unknown", "start_ms": 1000, "end_ms": 2000},
            ],
            None,
            1,
            "concurrency: FAIL (overlapping execution on same GPU)",
        ),
    ],
)
def test_check_concurrency_modes(
    xr, tmp_path, capsys, case, devs, gpu_sharing, expected_rc, expected_msg
):
    n = len(devs)
    cfg = {
        "arch": "gfx942",
        "fast_finish": True,
        "at_once": n,
        "concurrency_devices": devs,
    }
    if gpu_sharing:
        cfg["gpu_sharing"] = gpu_sharing
    exe = _make_check_runner(tmp_path, f"conc-{case}", cfg)
    run = tmp_path / f"run-{case}"
    write_run_json(run, {"alpha": [str(exe)]})
    write_envelope(run, runner="alpha", tester=1, orch=n + 2, at_once=n)
    rc = xr.main(["check", str(run), "alpha", "--install-id", "inst", "--concurrency"])
    assert rc == expected_rc
    assert expected_msg in capsys.readouterr().out


def test_check_concurrency_skips_single_slot_device_runner(xr, tmp_path, capsys):
    exe = _make_check_runner(
        tmp_path,
        "single-slot",
        {"arch": "gfx942", "approval": "none", "fast_finish": True, "at_once": 1},
    )
    run = tmp_path / "run-single-slot"
    write_run_json(run, {"alpha": [str(exe)]}, approval="none")
    rc = xr.main(["check", str(run), "alpha", "--install-id", "inst", "--concurrency"])
    assert rc == 0
    assert (
        "concurrency: SKIP (single-slot runner; jobs-at-once=1)"
        in capsys.readouterr().out
    )


def test_check_concurrency_finally_drains_remaining_jobs_on_fetch_error(
    xr, tmp_path, capsys
):
    exe = _make_check_runner(
        tmp_path,
        "partial-drain",
        {
            "arch": "gfx942",
            "fast_finish": True,
            "at_once": 2,
            "resources": "2 GPUs",
            "fail_fetch_indices": [1],
            "concurrency_devices": [
                {"host": "h0", "pci": "0000:01:00.0", "start_ms": 1000, "end_ms": 2000},
                {"host": "h0", "pci": "0000:02:00.0", "start_ms": 1000, "end_ms": 2000},
            ],
        },
    )
    run = tmp_path / "run-drain"
    write_run_json(run, {"alpha": [str(exe)]})
    write_envelope(run, runner="alpha", tester=1, orch=4, at_once=2)
    rc = xr.main(["check", str(run), "alpha", "--install-id", "inst", "--concurrency"])
    assert rc == 1
    assert "concurrency: FAIL" in capsys.readouterr().out
    states = [
        json.loads(p.read_text(encoding="utf-8"))["state"]
        for p in sorted((run / "c1" / "jobs").glob("*/job.json"))
    ]
    # 3 jobs submitted: step 2 SMOKE (fetched), conc job 1 (failed fetch), conc job 2 (still drained to fetched!)
    assert len(states) == 3
    assert states.count("fetched") == 2


def _write_fetched_job(run, cycle, job, runner, rows, logs):
    jdir = run / f"c{cycle}" / "jobs" / job
    jdir.mkdir(parents=True, exist_ok=True)
    out = run / f"c{cycle}" / "out" / job
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for rel, content in logs.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    (jdir / "job.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "runner": runner,
                "share": "tester",
                "state": "fetched",
                "out": str(out),
                "lanes": ["SMOKE"],
            }
        ),
        encoding="utf-8",
    )
    (jdir / "outcomes.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_summary_warnings_and_buckets(xr, tmp_path, capsys):
    # 1. Host-only run warning
    run_host = tmp_path / "run-host"
    write_run_json(run_host, {"h": ["/bin/h"]})
    data = json.loads((run_host / "run.json").read_text(encoding="utf-8"))
    data["describe"] = {"h": {"arch": "host"}}
    (run_host / "run.json").write_text(json.dumps(data), encoding="utf-8")
    assert xr.main(["summary", str(run_host)]) == 0
    assert "WARNING: HOST-ONLY RUN" in capsys.readouterr().out

    # 2. Device runner with SMOKE in c1 + host-only exploratory test in c2;
    #    g2 with arch mismatch + draft_other + device access error; g3 with zero SMOKE in c1..c2
    run_dev = tmp_path / "run-dev"
    write_run_json(
        run_dev, {"g1": ["/bin/g1"], "g2": ["/bin/g2"], "g3": ["/bin/g3"]}, cycle=2
    )
    ddata = json.loads((run_dev / "run.json").read_text(encoding="utf-8"))
    ddata["describe"] = {
        "g1": {"arch": "gfx942"},
        "g2": {"arch": "gfx950"},
        "g3": {"arch": "gfx942"},
    }
    (run_dev / "run.json").write_text(json.dumps(ddata), encoding="utf-8")

    # g1: SMOKE in c1 (testing c2->c1 fallback), c2 has only host exploratory test
    _write_fetched_job(
        run_dev,
        1,
        "j-smoke-c1",
        "g1",
        [
            "SMOKE/Smoke.DeviceListLoadedEngines\th\tgfx942\tdefault\tPASS\t0.1\tlogs/s.log"
        ],
        {
            "logs/s.log": (
                "SMOKE_DEVICE: host=h0 pci=0000:01:00.0 arch=gfx942 "
                "gcn_arch=gfx942 devices=1 start_ms=1 end_ms=2\n"
            )
        },
    )
    _write_fetched_job(
        run_dev,
        2,
        "j-host-only-c2",
        "g1",
        ["BB_API/test_python_import\th\tgfx942\tdefault\tPASS\t0.1\tlogs/h.log"],
        {"logs/h.log": "ok\n"},
    )
    # g2: SMOKE with arch mismatch + real draft_other Issue_42 + device_access_error
    _write_fetched_job(
        run_dev,
        2,
        "j-g2-c2",
        "g2",
        [
            "SMOKE/Smoke.DeviceListLoadedEngines\th\tgfx942\tdefault\tPASS\t0.1\tlogs/s.log",
            "WB_HKP/Issue_42\th\tgfx942\tdefault\tPASS\t0.1\tlogs/d.log",
            "WB_HKP/DeviceCrash\th\tgfx942\tdefault\tERROR\t0.1\tlogs/e.log",
        ],
        {
            "logs/s.log": (
                "SMOKE_DEVICE: host=h0 pci=0000:02:00.0 arch=gfx942 "
                "gcn_arch=gfx942 devices=1 start_ms=1 end_ms=2\n"
            ),
            "logs/d.log": "ok\n",
            "logs/e.log": "no HIP device visible (hipErrorNoDevice)\n",
        },
    )

    assert xr.main(["summary", str(run_dev)]) == 0
    out = capsys.readouterr().out
    assert "runner: g1 arch=gfx942 observed_arch=gfx942" in out
    assert "WARNING: SMOKE DEVICE VERIFICATION MISSING ON g1" not in out
    assert "WARNING: NO DEVICE EXECUTION VERIFIED ON g1" in out
    assert "runner: g2 arch=gfx950 observed_arch=gfx942" in out
    assert "WARNING: ARCH MISMATCH ON g2: declared=gfx950 observed=gfx942" in out
    assert "WARNING: NO DEVICE EXECUTION VERIFIED ON g2" not in out
    assert "WARNING: DEVICE ACCESS ERRORS ON g2: 1" in out
    assert "WARNING: SMOKE DEVICE VERIFICATION MISSING ON g3" in out
    assert "WARNING: NO DEVICE EXECUTION VERIFIED ON g3" in out


def test_xt_runner_end_to_end_with_local_gpu_runner(xr, tmp_path, capsys):
    local_runner = (
        Path(__file__).resolve().parents[1]
        / "skills"
        / "hipdnn-exploratory-testing"
        / "runners"
        / "local-gpu-runner.sh"
    )
    install = tmp_path / "install"
    (install / "lib" / "cmake" / "hipdnn_frontend").mkdir(parents=True)
    (
        install / "lib" / "cmake" / "hipdnn_frontend" / "hipdnn_frontendConfig.cmake"
    ).write_text("", encoding="utf-8")
    (install / "lib" / "cmake" / "hipdnn_test_sdk").mkdir(parents=True)
    (
        install / "lib" / "cmake" / "hipdnn_test_sdk" / "hipdnn_test_sdkConfig.cmake"
    ).write_text("", encoding="utf-8")
    (install / "lib" / "hipdnn_plugins" / "engines").mkdir(parents=True)
    (install / "python" / "hipdnn_frontend").mkdir(parents=True)

    common = tmp_path / "harness-common"
    common.mkdir()
    build_sh = common / "build-lane.sh"
    build_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'lane_dir=$1; build_dir=$3; id=$(basename "$lane_dir")\n'
        'mkdir -p "$build_dir/$id"\n'
        'cp -a "$lane_dir/." "$build_dir/$id/"\n',
        encoding="utf-8",
    )
    build_sh.chmod(0o755)
    run_sh = common / "run-tests.sh"
    run_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "out_dir=$2\n"
        'mkdir -p "$out_dir/logs/SMOKE"\n'
        'echo "import ok" > "$out_dir/logs/SMOKE/py.log"\n'
        'printf "SMOKE/test_python_import\\t0123456789ab\\thost\\tdefault\\tPASS\\t0.01\\tlogs/SMOKE/py.log\\n" >> "$out_dir/outcomes.tsv"\n',
        encoding="utf-8",
    )
    run_sh.chmod(0o755)

    state_dir = tmp_path / "runner-state"
    run = tmp_path / "run-e2e"
    smoke_dir = run / "lanes" / "SMOKE"
    smoke_dir.mkdir(parents=True)
    (smoke_dir / "test_smoke_python.py").write_text(
        "def test_python_import(): pass\n", encoding="utf-8"
    )
    runner_argv = [
        str(local_runner),
        "--name",
        "local-host",
        "--state-dir",
        str(state_dir),
        "--arch",
        "host",
        "--install",
        str(install),
        "--harness-common",
        str(common),
    ]
    write_run_json(run, {"local-host": runner_argv}, approval="none")

    assert xr.main(["describe", str(run), "local-host", "--record"]) == 0
    capsys.readouterr()
    assert (
        xr.main(
            [
                "prepare",
                str(run),
                "local-host",
                "--share",
                "orchestrator",
                "0123456789abcdef0123456789abcdef01234567",
                "default",
            ]
        )
        == 0
    )
    install_id = capsys.readouterr().out.strip()
    assert install_id == "0123456789ab-default"

    assert (
        xr.main(
            [
                "check",
                str(run),
                "local-host",
                "--install-id",
                install_id,
                "--concurrency",
            ]
        )
        == 0
    )
    check_out = capsys.readouterr().out
    assert "smoke-validate: PASS" in check_out
    assert "concurrency: SKIP (host-only runner)" in check_out

    assert xr.main(["summary", str(run)]) == 0
    sum_out = capsys.readouterr().out
    assert "WARNING: HOST-ONLY RUN" in sum_out
    assert "runner: local-host arch=host" in sum_out
