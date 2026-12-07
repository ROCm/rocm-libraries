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
    assert submit(xr, run) == 0
    capsys.readouterr()
    assert submit(xr, run) == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_runner.py submit: refused: tester share")
    assert counters(run) == (1, 0)
    assert len(calls(fake)) == 1
    assert submit(xr, run, share="orchestrator") == 0
    assert submit(xr, run, share="orchestrator") == 1
    assert counters(run) == (1, 1)


def test_refuses_at_jobs_at_once_with_retry_after(xr, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake, tester=4, at_once=1)
    assert submit(xr, run) == 0
    job = capsys.readouterr().out.strip()
    assert submit(xr, run) == 1
    cap = capsys.readouterr()
    assert cap.out == "retry-after: 2026-01-01T10:05:00Z\n"
    assert cap.err.startswith("xt_runner.py submit: refused: alpha has 1 jobs at once")
    assert counters(run) == (1, 0)
    (fake.parent / "jobs" / job).write_text(
        json.dumps({"run": RUN_NAME, "state": "done", "out": "x"}), encoding="utf-8"
    )
    assert submit(xr, run) == 0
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
    assert submit(xr, run, out=tmp_path / "evidence-out") == 0
    job = capsys.readouterr().out.strip()
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    capsys.readouterr()
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out == "running\n"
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
        bad_exe = tmp_path / f"exe-{msg.replace('/', '_')}"
        bad_exe.write_text(
            FAKE_RUNNER.replace(
                '"WB_HKP/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"',
                replacement,
            ),
            encoding="utf-8",
        )
        bad_exe.chmod(0o755)
        run = make_run(tmp_path, bad_exe, name=f"run-{msg.replace('/', '_')}")
        assert submit(xr, run, out=tmp_path / f"out-{msg.replace('/', '_')}") == 0
        job = capsys.readouterr().out.strip()
        assert xr.main(["fetch", str(run), "alpha", job]) == 1
        assert msg in capsys.readouterr().err
        assert read_job(run, job)["state"] != "fetched"

    no_out = tmp_path / "no-out-exe"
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
    assert submit(xr, run_missing, out=tmp_path / "out-missing") == 0
    job = capsys.readouterr().out.strip()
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
    assert "has 1 jobs at once" in cap.err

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


def _submit_in_child(xr, run, barrier, results):
    barrier.wait()
    results.put(submit(xr, run))


def test_two_processes_never_exceed_share(xr, tmp_path, fake):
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
            str(run / "c1" / "out"),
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
    assert events == ["status-enter", "status-exit", "fetch-enter"]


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
