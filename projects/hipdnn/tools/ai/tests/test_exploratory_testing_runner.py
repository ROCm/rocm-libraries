# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_runner.py.

The runner under test is a fake executable written into a temporary directory; no
scheduler or device is involved.
"""

import importlib.util
import json
import multiprocessing
import os
import stat
import subprocess
import sys
import threading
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


def test_submit_records_the_lane_ids_it_submitted(xr, xs, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    out = run / "c1" / "out"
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
                str(out),
                str(run / "lanes" / "A"),
                f"{run / 'lanes' / 'B'}:Suite.Case",
                "--timeout",
                "30",
            ]
        )
        == 0
    )
    job = capsys.readouterr().out.strip()
    meta = xs.parse_pin((run / "c1" / "jobs" / job / "JOB").read_text())
    assert meta["lanes"] == "A,B"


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


PREPARE_FAILS = """#!/bin/sh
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
"""


def failing_prepare_run(tmp_path, list_fails):
    bad = tmp_path / "bad-runner"
    bad.write_text(PREPARE_FAILS)
    bad.chmod(0o755)
    if list_fails:
        (tmp_path / "list-fails").write_text("")
    return fx.make_run_dir(
        tmp_path, "cycle 1 testing wave 1", runners=(f"alpha {bad} --arch gfx942",)
    )


def test_a_failing_prepare_records_and_counts_the_jobs_it_listed(
    xr, xs, tmp_path, capsys
):
    run = failing_prepare_run(tmp_path, list_fails=False)
    assert prepare(xr, run) == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_runner.py prepare: runner alpha prepare exited 1")
    meta = xs.parse_pin((run / "c1" / "jobs" / "job-x" / "JOB").read_text())
    assert (meta["runner"], meta["share"], meta["state"]) == (
        "alpha",
        "orchestrator",
        "running",
    )
    assert counters(xs, run) == (0, 1)


def test_a_failing_prepare_with_a_failing_list_counts_one_job(xr, xs, tmp_path, capsys):
    run = failing_prepare_run(tmp_path, list_fails=True)
    assert prepare(xr, run) == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_runner.py prepare: runner alpha prepare exited 1")
    assert counters(xs, run) == (0, 1)
    assert list((run / "c1" / "jobs").glob("*/JOB")) == []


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


def test_status_after_a_fetch_keeps_the_job_fetched(xr, xs, tmp_path, fake, capsys):
    run = make_run(tmp_path, fake)
    submit(xr, run, out=tmp_path / "evidence-out")
    job = capsys.readouterr().out.strip()
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    capsys.readouterr()
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out == "running\n"  # what the runner still reports
    meta = xs.parse_pin((run / "c1" / "jobs" / job / "JOB").read_text())
    assert meta["state"] == "fetched"


def test_fetch_rejects_malformed_outcomes_without_marking_fetched(
    xr, xs, tmp_path, fake, capsys
):
    bad_text = FAKE_RUNNER.replace(
        '"A1/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n"',
        '"malformed-row\\n"',
    )
    fake.write_text(bad_text, encoding="utf-8")
    run = make_run(tmp_path, fake)
    submit(xr, run, out=tmp_path / "evidence-out")
    job = capsys.readouterr().out.strip()
    assert xr.main(["fetch", str(run), "alpha", job]) == 1
    assert "outcomes.tsv" in capsys.readouterr().err
    meta = xs.parse_pin((run / "c1" / "jobs" / job / "JOB").read_text())
    assert meta["state"] != "fetched"
    assert not (run / "c1" / "jobs" / job / "outcomes.tsv").exists()


def test_fetch_rejects_missing_outcomes_without_marking_fetched(
    xr, xs, tmp_path, fake, capsys
):
    no_out_text = FAKE_RUNNER.replace(
        '    (out / "outcomes.tsv").write_text("A1/test_x\\thead\\tgfx942\\tdefault\\tPASS\\t0.1\\tlog\\n")',
        "    pass",
    )
    fake.write_text(no_out_text, encoding="utf-8")
    run = make_run(tmp_path, fake)
    submit(xr, run, out=tmp_path / "evidence-out")
    job = capsys.readouterr().out.strip()
    assert xr.main(["fetch", str(run), "alpha", job]) == 1
    assert "not found after fetch" in capsys.readouterr().err
    meta = xs.parse_pin((run / "c1" / "jobs" / job / "JOB").read_text())
    assert meta["state"] != "fetched"
    assert not (run / "c1" / "jobs" / job / "outcomes.tsv").exists()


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


def test_a_failing_submit_is_reported_and_counts_against_the_share(
    xr, xs, tmp_path, capsys
):
    """The remote job may exist even though the runner exited non-zero."""
    bad = tmp_path / "bad-runner"
    bad.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    bad.chmod(0o755)
    run = fx.make_run_dir(tmp_path, "cycle 1 testing wave 1", runners=(f"alpha {bad}",))
    assert submit(xr, run) == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_runner.py submit: runner alpha submit exited 3: boom")
    assert counters(xs, run) == (1, 0)
    assert list((run / "c1" / "jobs").glob("*/JOB")) == []  # no job id to record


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


# two runners
SLOW_RUNNER = f"""#!{sys.executable}
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
args = sys.argv[1:]
arch, cmd = args[1], args[2]
if cmd == "submit":
    if arch == "gfx942":  # this runner stays inside `submit` until released
        (root / "started").write_text("x")
        (root / "go").read_text()
    print("job-" + arch)
elif cmd == "list":
    pass
else:
    sys.exit(2)
"""


def _read_fifo(path, box):
    box.append(Path(path).read_text())


def test_two_runners_never_overwrite_each_others_envelope_counters(xr, xs, tmp_path):
    """Runner alpha is inside its runner call while runner beta submits and counts."""
    exe = tmp_path / "slow-runner"
    exe.write_text(SLOW_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    os.mkfifo(tmp_path / "started")
    os.mkfifo(tmp_path / "go")
    run = fx.make_run_dir(
        tmp_path,
        "cycle 1 testing wave 1",
        runners=(f"alpha {exe} --arch gfx942", f"beta {exe} --arch gfx950"),
    )

    def submit_argv(runner):
        return [
            "submit", str(run), runner, "--share", "tester", "--now", NOW,
            "--", "inst", str(run / "c1" / "out"), "lane-a",
        ]  # fmt: skip

    slow = subprocess.Popen(
        [sys.executable, str(fx.SCRIPTS / "xt_runner.py"), *submit_argv("alpha")],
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
        assert xr.main(submit_argv("beta")) == 0  # completes while alpha is blocked
        (tmp_path / "go").write_text("x")  # release alpha
        out, err = slow.communicate(timeout=60)
    finally:
        slow.kill()
    assert slow.returncode == 0, err
    rows = {
        r["runner"]: r
        for r in xs.parse_envelope((run / "c1" / "ENVELOPE.md").read_text())
    }
    assert (rows["alpha"]["tester_used"], rows["beta"]["tester_used"]) == (1, 1)
    assert (rows["alpha"]["orch_used"], rows["beta"]["orch_used"]) == (0, 0)
    assert {p.parent.name for p in (run / "c1" / "jobs").glob("*/JOB")} == {
        "job-gfx942",
        "job-gfx950",
    }


# two cycles
def start_cycle_2(xs, run, at_once=2):
    (run / "STATUS").write_text("cycle 2 testing wave 3\n", encoding="utf-8")
    (run / "c2").mkdir()
    (run / "c2" / "ENVELOPE.md").write_text(
        xs.write_envelope(
            [
                dict(
                    runner="alpha",
                    approved=8,
                    walltime="1h",
                    at_once=at_once,
                    tester_share=4,
                    orch_share=4,
                    tester_used=0,
                    orch_used=0,
                )
            ]
        ),  # fmt: skip
        encoding="utf-8",
    )


def counters_of(xs, run, cycle):
    row = xs.parse_envelope((run / f"c{cycle}" / "ENVELOPE.md").read_text())[0]
    return row["tester_used"], row["orch_used"]


def finish_fake_job(fake, job):
    p = fake.parent / "jobs" / job
    p.write_text(json.dumps({**json.loads(p.read_text()), "state": "done"}))


def test_a_job_still_running_from_the_previous_cycle_counts_as_live(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, at_once=1)
    assert submit(xr, run) == 0
    (job,) = [p.parent.name for p in (run / "c1" / "jobs").glob("*/JOB")]
    start_cycle_2(xs, run, at_once=1)
    capsys.readouterr()
    assert submit(xr, run, out=run / "c2" / "out") == 1
    cap = capsys.readouterr()
    assert "retry-after: " in cap.out
    assert "refused: alpha has 1 jobs at once (limit 1)" in cap.err
    assert counters_of(xs, run, 2) == (0, 0)
    finish_fake_job(fake, job)
    assert submit(xr, run, out=run / "c2" / "out") == 0
    assert counters_of(xs, run, 2) == (1, 0)  # only the current cycle's envelope
    assert counters_of(xs, run, 1) == (1, 0)
    assert "state: done" in (run / "c1" / "jobs" / job / "JOB").read_text()
    assert len(list((run / "c2" / "jobs").glob("*/JOB"))) == 1


def test_status_and_fetch_find_a_job_of_an_earlier_cycle(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    assert submit(xr, run) == 0
    (job,) = [p.parent.name for p in (run / "c1" / "jobs").glob("*/JOB")]
    start_cycle_2(xs, run)
    finish_fake_job(fake, job)
    capsys.readouterr()
    assert xr.main(["status", str(run), "alpha", job]) == 0
    assert capsys.readouterr().out == "done\n"
    assert xr.main(["fetch", str(run), "alpha", job]) == 0
    assert "outcomes: 1" in capsys.readouterr().out
    assert (run / "c1" / "jobs" / job / "outcomes.tsv").is_file()
    assert not (run / "c2" / "jobs").exists() or not list(
        (run / "c2" / "jobs").glob("*/")
    )
    assert "state: fetched" in (run / "c1" / "jobs" / job / "JOB").read_text()


def test_a_job_id_recorded_in_an_earlier_cycle_is_not_recorded_again(
    xr, xs, tmp_path, capsys
):
    same = tmp_path / "same-runner"
    same.write_text('#!/bin/sh\n[ "$1" = submit ] && echo job-1\nexit 0\n')
    same.chmod(0o755)
    run = fx.make_run_dir(
        tmp_path, "cycle 1 testing wave 1", runners=(f"alpha {same}",)
    )
    assert submit(xr, run) == 0
    start_cycle_2(xs, run)
    capsys.readouterr()
    assert submit(xr, run, out=run / "c2" / "out") == 1
    assert "job job-1 is already recorded" in capsys.readouterr().err


def test_prepare_in_a_later_cycle_does_not_record_earlier_jobs(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake)
    assert prepare(xr, run) == 0
    assert counters(xs, run) == (0, 1)
    start_cycle_2(xs, run)
    assert prepare(xr, run) == 0  # same install: the runner adds no job
    assert counters_of(xs, run, 2) == (0, 0)
    assert not (run / "c2" / "jobs").exists() or not list(
        (run / "c2" / "jobs").glob("*/JOB")
    )


# describe --record
def test_describe_record_replaces_the_runners_describe_line(
    xr, xs, tmp_path, fake, capsys
):
    run = make_run(tmp_path, fake, approval="none")
    assert (
        xs.describe_map(xs.parse_pin((run / "PIN.md").read_text()))["alpha"]["approval"]
        == "none"
    )
    capsys.readouterr()
    assert xr.main(["describe", str(run), "alpha", "--record"]) == 0
    assert capsys.readouterr().out == "describe: alpha arch=gfx942 approval=per-cycle\n"
    pin = xs.parse_pin((run / "PIN.md").read_text())
    assert pin["describe"] == ["alpha arch=gfx942 approval=per-cycle"]
    assert pin["head"] == "0123456789abcdef" and pin["grace"] == "15 min"
    assert pin["runners"] == [f"alpha {fake} --arch gfx942"]
    assert xr.main(["describe", str(run), "alpha"]) == 0
    assert capsys.readouterr().out == "arch: gfx942\napproval: per-cycle\n"


def test_status_and_fetch_reject_foreign_runner_job(xr, tmp_path, fake, capsys):
    run = fx.make_run_dir(
        tmp_path,
        "cycle 1 testing wave 1",
        runners=(f"alpha {fake} --arch gfx942", f"beta {fake} --arch gfx942"),
    )
    assert submit(xr, run) == 0
    (job,) = [p.parent.name for p in (run / "c1" / "jobs").glob("*/JOB")]
    job_file = run / "c1" / "jobs" / job / "JOB"
    before = job_file.read_bytes()
    calls_before = len(calls(fake))
    capsys.readouterr()
    for cmd in ("status", "fetch"):
        assert xr.main([cmd, str(run), "beta", job]) == 1
        cap = capsys.readouterr()
        assert cap.out == ""
        err = cap.err.strip()
        assert err.startswith(f"xt_runner.py {cmd}: ") and "\n" not in err
        assert "belongs to runner 'alpha', not 'beta'" in err
    assert job_file.read_bytes() == before
    assert len(calls(fake)) == calls_before
