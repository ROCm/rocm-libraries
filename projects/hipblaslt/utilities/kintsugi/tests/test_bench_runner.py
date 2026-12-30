# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exercise the complete bind-and-measure protocol without loading HIP."""

import argparse
import csv
import shutil
import signal
import sys
from copy import deepcopy
from functools import partial
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi.parameters import tunable_parameter, tunable_parameters

from .. import bench_runner, binding, launch, scheduler
from ..cli import main
from ..decision import decide
from ..schema import SchemaError, decode, edit_id, encode, sha256
from ..scoring import OrigamiScorer
from . import cases

CAPTURES = Path(__file__).parent / "fixtures" / "bench"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    folder = shutil.copytree(CAPTURES, tmp_path / "bench")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(scheduler, "detect_devices", lambda requested: [scheduler.Device("3")])
    monkeypatch.setattr(
        scheduler,
        "run_tasks",
        partial(scheduler.run_tasks, lock_dir=tmp_path / "locks"),
    )
    return folder


def arguments(*flags):
    parser = argparse.ArgumentParser()
    bench_runner.add_arguments(parser)
    return parser.parse_args(flags)


def capture(folder, stage):
    return decode((folder / f"{stage}.json").read_bytes())


def replace(folder, stage, section, **fields):
    document = capture(folder, stage)
    document[section].update(fields)
    (folder / f"{stage}.json").write_bytes(encode(document))


def calls(folder):
    return [decode(line) for line in (folder / "calls").read_bytes().splitlines()]


def option(command, name):
    return command[command.index(name) + 1]


@pytest.fixture
def plan():
    probe = capture(CAPTURES, "probe")
    edit = cases.edit(
        parameter=cases.NON_DIRECTIONAL,
        solution_index=13,
        solution_id=probe["solution"]["uid"],
        problem=dict(m=768, n=77, k=768, batch=1),
    )
    return dict(
        cases.candidates(edit),
        compute_units=32,
        problem_type=dict(
            DataTypeA="H",
            DataTypeB="H",
            DestDataType="H",
            ComputeDataType="S",
            TransposeA=False,
            TransposeB=False,
        ),
    )


def run(bench, plan, *flags):
    args = arguments("--bench", str(bench / "fake_bench.py"), "--devices", "3", *flags)
    return bench_runner.run(args, plan["edits"], plan=plan)


def one(bench, plan, *flags):
    (record,), _ = run(bench, plan, "--repeats", "2", *flags)
    return record


def test_bind_then_alternate_installed_index(bench, plan, monkeypatch):
    monkeypatch.setenv("HIPBLASLT_TUNING_MODE", "cache")
    monkeypatch.setenv("HIPBLASLT_TUNING_OVERLAY", "1")
    (record,), environment = run(bench, plan)
    edit = plan["edits"][0]
    assert bench_runner.validate_record(record, edit, plan) is None
    assert record["schema"] == "kintsugi.measurement/1"
    assert record["edit_id"] == edit["id"]
    assert record["verifier"] == "bench"
    assert record["detail"] is record["bitwise_ok"] is None
    assert record["decision"] == "win"
    assert record["noise_floor_pct"] == 1
    assert record["max_spread_pct"] == 5
    assert record["timing_status"] == dict(converged=10, stable=0, noisy=0)
    assert record["repeats"] == 5
    assert record["relaunches"] == 0
    pair = {stage: capture(bench, stage)["timing"]["us"] for stage in ("baseline", "edited")}
    assert record["pairs_us"] == [pair] * 5
    for name, value in decide([pair] * 5, 1).items():
        assert record[name] == value

    probe = capture(bench, "probe")
    with (bench / "probe.csv").open(newline="") as stream:
        _, columns, values = csv.reader(stream)
    columns[0] = columns[0].lstrip()
    assert record["incumbent"] == dict(
        columns=columns,
        values=values,
        solution_uid=edit["solution_id"],
        solution_index=26,
        solution_name=probe["solution"]["name"],
        kernel_names=probe["solution"]["kernel_names"],
    )
    assert environment == dict(
        bench_sha256=sha256((bench / "fake_bench.py").read_bytes()),
        hipblaslt_build="fixture-build",
        gcn_arch_name="gfx1201",
        compute_units=32,
        devices=[dict(id="3", name=probe["device"]["name"])],
    )
    assert record["device"] == environment["devices"][0]

    launches = calls(bench)
    assert [call["stage"] for call in launches] == ["probe"] + [
        "baseline",
        "edited",
    ] * 5
    for call in launches:
        assert call["device"] == "3"
        assert call["argv"] == record["commands"][call["stage"]]
        # the workspace of the default evaluation methodology
        assert option(call["argv"], "--workspace") == "134217728"
        assert "--c_equal_d" in call["argv"]
        assert option(call["argv"], "--alpha") == "1"
        assert option(call["argv"], "--beta") == "0"
        assert option(call["argv"], "--batch_count") == "1"
    tuning = launches[0]["tuning"]
    assert not Path(tuning.pop("HIPBLASLT_TUNING_CACHE_PATH")).exists()
    assert tuning == binding.PROBE_ENV
    assert all(not call["tuning"] for call in launches[1:])
    commands = record["commands"]
    assert option(commands["probe"], "--api_method") == "c"
    assert option(commands["probe"], "--requested_solution") == "1"
    assert "--solution_index" not in commands["probe"]
    assert "--adaptive" not in commands["probe"]
    assert commands["probe"][-4:] == ["-j", "0", "-i", "1"]
    baseline = commands["baseline"]
    assert option(baseline, "--api_method") == "cpp"
    assert option(baseline, "--algo_method") == "index"
    assert option(baseline, "--solution_index") == "26"
    assert edit["solution_index"] != 26
    assert "-i" not in baseline and "-j" not in baseline
    assert baseline[-2:] == ["--adaptive", "--use_gpu_timer"]
    assert arguments().timeout == 60
    parameter = tunable_parameter(edit["param"])
    assert commands["edited"] == baseline + [parameter.bench_option, str(edit["to"])]


@pytest.mark.parametrize("parameter", tunable_parameters().values(), ids=lambda item: item.label)
def test_apply_one_table_option_and_forward_extra_arguments(bench, plan, parameter):
    edit = plan["edits"][0]
    edit.update(
        param=parameter.name,
        to=parameter.neutral,
        direction=parameter.direction(parameter.alternative, parameter.neutral),
    )
    edit["from"] = parameter.alternative
    edit["id"] = edit_id(edit, plan["source"])
    applied = capture(bench, "baseline")["applied"]
    applied[parameter.bench_option.removeprefix("--")] = edit["to"]
    replace(bench, "edited", "requested", **{key: [value] for key, value in applied.items()})
    replace(bench, "edited", "applied", **applied)
    for stage in ("probe", "baseline", "edited"):
        replace(bench, stage, "problem", workspace=4096)
    replace(bench, "baseline", "timing", status="stable")
    timing = capture(bench, "baseline")["timing"]
    replace(bench, "edited", "timing", us=timing["us"] / 2, gflops=timing["gflops"] * 2)
    record = one(
        bench,
        plan,
        "--bench-args=--initialization 'rand_int'",
        "--max-spread-pct",
        "2.5",
        "--workspace",
        "4096",
    )
    assert record["decision"] == "win", record["detail"]
    assert record["timing_status"] == dict(converged=2, stable=2, noisy=0)
    assert record["max_spread_pct"] == 2.5
    bench_runner.validate_record(record, edit, plan)
    for call in calls(bench):
        command = call["argv"]
        assert command[-2:] == ["--initialization", "rand_int"]
        assert option(command, "--workspace") == "4096"
        assert ("--use_gpu_timer" in command) == (call["stage"] != "probe")
        assert (parameter.bench_option in command) == (call["stage"] == "edited")


def test_different_incumbent_skips_before_timing(bench, plan):
    edit = plan["edits"][0]
    replace(bench, "probe", "solution", uid="0uDifferent")
    record = one(bench, plan)
    assert record["decision"] == "skipped"
    assert edit["solution_id"] in record["detail"] and "0uDifferent" in record["detail"]
    assert [call["stage"] for call in calls(bench)] == ["probe"]


@pytest.mark.parametrize("status", ["noisy", "-"])
def test_nonconverging_launch_is_retained_but_cannot_decide(bench, plan, tmp_path, status):
    replace(bench, "edited", "timing", status=status)
    flags = ["--receipts", str(tmp_path / "receipts")]
    record = one(bench, plan, *flags)
    assert record["decision"] == "unresolved" and "2 of 4" in record["detail"]
    assert record["timing_status"] == dict(converged=2, stable=0, noisy=2)
    assert len(record["pairs_us"]) == 2 and record["relaunches"] == 0
    assert one(bench, plan, *flags) == record
    assert len(calls(bench)) == 5
    bench_runner.validate_record(record, plan["edits"][0], plan)
    with pytest.raises(SchemaError):
        bench_runner.validate_record(
            dict(record, decision="win", detail=None), plan["edits"][0], plan
        )


def test_spread_gate_uses_the_recorded_limit_on_replay(bench, plan, tmp_path, monkeypatch):
    samples = iter([100, 90, 104, 90])
    monkeypatch.setattr(binding, "_elapsed", lambda *args: next(samples))
    flags = ["--receipts", str(tmp_path / "receipts"), "--max-spread-pct", "2"]
    record = one(bench, plan, *flags)
    assert record["decision"] == "unresolved" and "limit 2%" in record["detail"]
    assert record["max_spread_pct"] == 2
    assert one(bench, plan, *flags) == record
    assert len(calls(bench)) == 5
    bench_runner.validate_record(record, plan["edits"][0], plan)
    with pytest.raises(SchemaError):
        bench_runner.validate_record(dict(record, max_spread_pct=5), plan["edits"][0], plan)


def test_unstable_receipt_resumes_next_to_a_win(bench, plan, tmp_path, monkeypatch):
    second = dict(plan["edits"][0], exact_index=1)
    second["id"] = edit_id(second, plan["source"])
    plan["edits"].append(second)
    samples = iter([100, 90, 100, 90, 100, 90, 180, 90])
    monkeypatch.setattr(binding, "_elapsed", lambda *args: next(samples))
    flags = ["--receipts", str(tmp_path / "receipts"), "--repeats", "2"]
    records, environment = run(bench, plan, *flags)
    assert [record["decision"] for record in records] == ["win", "unresolved"]
    assert "baseline spread" in records[1]["detail"]
    assert run(bench, plan, *flags, "--retry-errors") == (records, environment)
    assert len(calls(bench)) == 10


def test_replay_requires_adaptive_timing_evidence(bench, plan):
    record = one(bench, plan)
    for corrupt in (
        lambda row: row.pop("max_spread_pct"),
        lambda row: row.update(max_spread_pct=True),
        lambda row: row.pop("timing_status"),
        lambda row: row["timing_status"].update(noisy=True),
        lambda row: row["timing_status"].update(converged=3),
        lambda row: row["timing_status"].update(converged=5, stable=-1),
        lambda row: row["timing_status"].update(noisy=1, converged=3),
        lambda row: row["timing_status"].update(unknown=0),
        lambda row: row["commands"]["baseline"].remove("--adaptive"),
        lambda row: row["commands"]["edited"].remove("--use_gpu_timer"),
    ):
        damaged = deepcopy(record)
        corrupt(damaged)
        with pytest.raises(SchemaError):
            bench_runner.validate_record(damaged, plan["edits"][0], plan)


@pytest.mark.parametrize("flag", ["--gpu-timer", "--no-gpu-timer", "--cold-iters=4", "--iters=48"])
def test_fixed_timing_options_are_not_accepted(flag, capsys):
    with pytest.raises(SystemExit) as caught:
        arguments(flag)
    assert caught.value.code == 2
    # Refused as no option at all, whatever its value.
    assert f"error: unrecognized arguments: {flag}\n" in capsys.readouterr().err


@pytest.mark.parametrize("units", [None, 64, 32])
def test_automatic_splits_require_plan_compute_units(bench, plan, units):
    plan["edits"][0]["derived_changes"] = {"AutoGSU": [-1, 2]}
    plan["compute_units"] = units
    record = one(bench, plan)
    if units == 32:
        assert record["decision"] == "win"
    else:
        assert record["decision"] == "skipped"
        assert "32" in record["detail"] and str(units) in record["detail"]
        assert len(calls(bench)) == 1


@pytest.mark.parametrize(
    "before, after",
    [("F8", "f8_r"), ("B8", "bf8_r"), ("F8N", "f8_fnuz_r"), ("B8N", "bf8_fnuz_r")],
)
def test_fp8_formats_and_transposes(plan, before, after):
    problem_type = dict(plan["problem_type"], DataTypeA=before, DataTypeB=before, TransposeA=True)
    problem = launch.problem(problem_type, plan["edits"][0]["problem"])
    assert problem["a_type"] == problem["b_type"] == after
    assert problem["transA"] == "T" and problem["transB"] == "N"


def test_unsupported_type_is_an_edit_error(bench, plan):
    plan["problem_type"]["DataTypeA"] = "unknown"
    record = one(bench, plan)
    assert record["decision"] == "error"
    assert "DataTypeA" in record["detail"] and "unknown" in record["detail"]
    assert not (bench / "calls").exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ("missing", "did not write"),
        ("duplicate", "exactly one"),
        ("index", "solution index"),
        ("shape", "cache problem"),
        ("search", "one-candidate"),
        ("stamp", "build stamp"),
    ],
)
def test_refuse_unbound_cache_rows(bench, plan, change, message):
    path = bench / "probe.csv"
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    if change == "missing":
        path.unlink()
    else:
        if change == "duplicate":
            rows.append(rows[-1])
        else:
            field = dict(
                index="solution_index",
                shape="m",
                search="search_max_candidates",
                stamp="git_version",
            )[change]
            rows[-1][rows[1].index(field)] = "99"
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
    record = one(bench, plan)
    assert record["decision"] == "error"
    assert message in record["detail"] and "diagnostic from probe" in record["detail"]
    assert len(calls(bench)) == 1


@pytest.mark.parametrize(
    "stage, section, change, message",
    [
        ("probe", "solution", dict(uid="0u0"), "UID"),
        ("probe", "problem", dict(alpha=True), "problem"),
        ("probe", "problem", dict(workspace=0), "problem"),
        ("baseline", "solution", dict(name="other"), "name"),
        ("baseline", "solution", dict(index=42), "index"),
        ("baseline", "device", dict(CUs=1), "device"),
        ("edited", "solution", dict(uid="0uOther"), "uid"),
        ("edited", "solution", dict(kernel_names=["other"]), "kernel"),
        ("edited", "solution", dict(kernel_name="other"), "kernel"),
        ("edited", "problem", dict(stride_a=12), "problem"),
        ("edited", "timing", dict(iters=0), "timing"),
        ("edited", "timing", dict(use_gpu_timer=0), "timing"),
        ("edited", "timing", dict(status=None), "timing"),
        ("edited", "timing", dict(us=0), "per-call"),
        ("edited", "timing", dict(gflops=1), "throughput"),
        ("edited", "validation", dict(failures=1), "validation"),
        ("edited", "validation", dict(relaunches_match=0), "relaunches_match"),
        ("edited", "validation", dict(norm_error=None), "norm_error"),
        ("edited", "validation", dict(row_uniform="FAIL"), "row_uniform"),
    ],
)
def test_bad_result_refuses_the_entire_edit(bench, plan, stage, section, change, message):
    replace(bench, stage, section, **change)
    record = one(bench, plan)
    assert record["decision"] == "error", record["detail"]
    assert message in record["detail"] and f"diagnostic from {stage}" in record["detail"]
    assert "pairs_us" not in record
    assert calls(bench)[-1]["stage"] == stage


def test_throughput_is_checked_only_for_a_plain_gemm(bench, plan):
    """With an activation the reported rate is not 2mnk per call, so only the time is read."""
    for stage in ("probe", "baseline", "edited"):
        replace(bench, stage, "problem", activation_type="relu")
    replace(bench, "edited", "timing", gflops=1)
    record = one(bench, plan, "--bench-args=--activation_type relu")
    assert record["decision"] == "win" and record["detail"] is None


@pytest.mark.parametrize("section", ["requested", "applied"])
def test_edited_launch_must_apply_its_override(bench, plan, section):
    replace(bench, "edited", section, **capture(bench, "baseline")[section])
    record = one(bench, plan)
    assert record["decision"] == "error" and section in record["detail"]


@pytest.mark.parametrize(
    "extra, expected",
    [
        ("--verify_strict", "CPU validation"),
        ("--ulp", "ULP results"),
        ("--post_bench_verify_iters 2", "relaunches_match"),
        ("--uniform_check column", "col_uniform"),
    ],
)
def test_missing_requested_checks_are_not_a_pass(bench, plan, extra, expected):
    if extra != "--verify_strict":
        replace(bench, "probe", "validation", norm_error=0, atol=1e-6, rtol=1e-6)
    record = one(bench, plan, "--bench-args=" + extra)
    assert record["decision"] == "error" and expected in record["detail"]
    assert [call["stage"] for call in calls(bench)] == ["probe"]


def test_reference_and_repeat_checks_do_not_claim_cross_edit_equality(bench, plan):
    for stage in ("probe", "baseline", "edited"):
        replace(
            bench,
            stage,
            "validation",
            norm_error=0.00002,
            atol=1e-6,
            rtol=0.01,
            relaunches_match=1,
        )
    record = one(bench, plan, "--bench-args=--verify_strict --post_bench_verify_iters 2")
    assert record["detail"] is None
    assert record["bitwise_ok"] is None


@pytest.mark.parametrize("failure", ["status", "nonzero", "missing", "duplicate", "timeout"])
def test_bench_errors_keep_real_diagnostics(bench, plan, monkeypatch, failure):
    result = bench / "edited.json"
    flags = []
    if failure == "status":
        shutil.copyfile(bench / "rejected.json", result)
        expected = [
            "exited 0",
            "HIPBLAS_STATUS_INVALID_VALUE",
            "getAlgosFromIndex rejected",
        ]
    elif failure == "nonzero":
        monkeypatch.setenv("FAKE_NONZERO", "edited")
        expected = ["exited 23"]
    elif failure == "missing":
        result.unlink()
        expected = ["no structured"]
    elif failure == "duplicate":
        result.write_bytes(result.read_bytes() * 2)
        expected = ["Extra data"]
    else:
        monkeypatch.setenv("FAKE_TIMEOUT", "edited")
        flags = ["--timeout", "1"]
        expected = ["timed out", "waiting for launch"]
    if failure != "timeout":
        expected.append("diagnostic from edited")
    record = one(bench, plan, *flags)
    assert record["decision"] == "error"
    assert record["relaunches"] == 0
    assert all(part in record["detail"] for part in expected), record["detail"]
    assert "SharedSignalPool" not in record["detail"]
    assert [call["stage"] for call in calls(bench)] == ["probe", "baseline", "edited"]


def signal_exits(monkeypatch, deaths, *, output="empty"):
    """Reproduce observed subprocess results without sending signals or dumping core."""
    run_process = launch.subprocess.run
    launches = count(1)

    def interrupted(command, **kwargs):
        result = kwargs["cwd"] / launch.OUTPUT
        assert not result.exists()
        cache = kwargs["env"].get("HIPBLASLT_TUNING_CACHE_PATH")
        assert not cache or not Path(cache).exists()
        process = run_process(command, **kwargs)
        if cause := deaths.get(next(launches)):
            process.returncode = -cause
            process.stderr = (
                b"terminate called after throwing an instance of 'rocr::AMD::hsa_exception'\n"
                if cause == signal.SIGABRT
                else b""
            )
            if output == "missing":
                result.unlink()
            elif output != "reported":
                result.write_bytes(b"{" if output == "partial" else b"")
        return process

    monkeypatch.setattr(launch.subprocess, "run", interrupted)


@pytest.mark.parametrize("output", ["empty", "missing"])
def test_relaunch_only_the_failed_process(bench, plan, monkeypatch, tmp_path, output):
    deaths = {1: signal.SIGABRT, 2: signal.SIGABRT, 4: signal.SIGSEGV, 6: signal.SIGSEGV}
    signal_exits(monkeypatch, deaths, output=output)
    flags = ["--receipts", str(tmp_path / "receipts")]
    record = one(bench, plan, *flags)
    assert record["decision"] == "win" and record["relaunches"] == 4
    assert record["timing_status"] == dict(converged=4, stable=0, noisy=0)
    assert len(record["pairs_us"]) == 2
    assert one(bench, plan, *flags) == record
    stages = [call["stage"] for call in calls(bench)]
    assert stages == ["probe"] * 3 + ["baseline"] * 2 + ["edited"] * 2 + ["baseline", "edited"]


@pytest.mark.parametrize("limit", [None, 0, 1])
@pytest.mark.parametrize("cause", [signal.SIGABRT, signal.SIGSEGV])
def test_signal_exhaustion_discards_all_pairs(bench, plan, monkeypatch, limit, cause):
    signal_exits(monkeypatch, {4: cause, 5: cause, 6: cause})
    flags = [] if limit is None else ["--launch-retries", str(limit)]
    record = one(bench, plan, *flags)
    assert record["decision"] == "error" and "pairs_us" not in record
    assert f"baseline launch died from {cause.name} before writing a result" in record["detail"]
    if cause == signal.SIGABRT:
        assert "hsa_exception" in record["detail"]
    assert record["relaunches"] == (2 if limit is None else limit)
    assert len(calls(bench)) == 4 + record["relaunches"]


@pytest.mark.parametrize(
    "cause, name, output",
    [
        (signal.SIGABRT, "SIGABRT", "partial"),
        (signal.SIGABRT, "SIGABRT", "reported"),
        # A real-time signal has no name, so the report gives its number.
        (signal.SIGRTMIN + 1, f"signal {signal.SIGRTMIN + 1}", "reported"),
    ],
)
def test_never_relaunch_after_output(bench, plan, monkeypatch, cause, name, output):
    signal_exits(monkeypatch, {3: cause}, output=output)
    record = one(bench, plan)
    assert record["decision"] == "error" and record["relaunches"] == 0
    assert name in record["detail"] and len(calls(bench)) == 3
    assert f"edited launch died from {name}: " in record["detail"]


def test_ctrl_c_does_not_relaunch(bench, plan, monkeypatch):
    signal_exits(monkeypatch, {1: signal.SIGINT})
    with pytest.raises(KeyboardInterrupt):
        one(bench, plan)
    assert len(calls(bench)) == 1


def refuse(bench, stage, **changes):
    """Replay a refused tuning at the test dimensions, preserving its echoed type defaults."""
    refusal = capture(bench, "support")
    launch = capture(bench, stage)
    for field, value in launch["problem"].items():
        if field in ("m", "n", "k") or field.startswith(("ld", "stride_")):
            refusal["problem"][field] = value
    refusal["requested"] = launch["requested"]
    refusal.update(changes)
    (bench / f"{stage}.json").write_bytes(encode(refusal))
    return refusal


@pytest.mark.parametrize("stage", ["probe", "baseline", "edited"])
def test_only_an_edited_support_refusal_is_skipped(bench, plan, stage):
    refusal = refuse(bench, stage)
    result = one(bench, plan)
    assert result["decision"] == ("skipped" if stage == "edited" else "error")
    assert refusal["hipblas_status"] in result["detail"]
    assert refusal["message"] in result["detail"]
    assert "SharedSignalPool" not in result["detail"]
    assert "pairs_us" not in result
    assert calls(bench)[-1]["stage"] == stage


@pytest.mark.parametrize(
    "change",
    [
        dict(status="error"),
        dict(hipblas_status="HIPBLAS_STATUS_INTERNAL_ERROR"),
        dict(message=""),
        dict(timing={}),
        dict(requested={}),
        dict(problem={}),
        dict(device={}),
    ],
)
def test_malformed_refusal_is_an_error(bench, plan, change):
    refuse(bench, "edited", **change)
    assert one(bench, plan)["decision"] == "error"


def test_process_failure_wins_over_a_rejection(bench, plan, monkeypatch):
    refuse(bench, "edited")
    monkeypatch.setenv("FAKE_NONZERO", "edited")
    result = one(bench, plan)
    assert result["decision"] == "error" and "exited 23" in result["detail"]


@pytest.mark.parametrize(
    "extra",
    [
        "--solution_index=4",
        "--solution_uid 0uR2wL16y7Da",
        "-i 2",
        "--device 2",
        "--output_json path",
        "--adaptive_noise_threshold 0",
        "--initialization 'unclosed",
        *[item.bench_option + " 1" for item in tunable_parameters().values()],
    ],
)
def test_invalid_extra_arguments_are_input_errors(bench, plan, extra, capsys):
    with pytest.raises(SystemExit) as caught:
        run(bench, plan, "--bench-args=" + extra)
    assert caught.value.code == 2
    assert "--bench-args" in capsys.readouterr().err
    assert not (bench / "calls").exists()


def test_missing_bench_is_a_setup_error(bench, plan):
    (bench / "fake_bench.py").unlink()
    with pytest.raises(FileNotFoundError, match="fake_bench"):
        run(bench, plan)


@pytest.mark.parametrize(
    "flag, value, message",
    [
        ("--repeats", "1", "--repeats must be at least 2"),
        ("--noise-floor-pct", "0", "--noise-floor-pct must be between 0 and 100"),
        ("--max-spread-pct", "0", "--max-spread-pct must be positive and finite"),
        ("--max-spread-pct", "inf", "--max-spread-pct must be positive and finite"),
        # --cold-iters and --iters are no options, whatever their value.
        ("--cold-iters", "-1", "unrecognized arguments: --cold-iters -1"),
        ("--iters", "0", "unrecognized arguments: --iters 0"),
        ("--timeout", "0", "--timeout must be positive and finite"),
        ("--timeout", "inf", "--timeout must be positive and finite"),
        ("--launch-retries", "-1", "--launch-retries must be a nonnegative integer"),
        ("--workspace", "-1", "--workspace must be nonnegative"),
        ("--max-workers", "0", "--max-workers must be positive"),
    ],
)
def test_bad_controls_fail_before_launch(bench, plan, flag, value, message, capsys):
    with pytest.raises(SystemExit) as caught:
        run(bench, plan, flag, value)
    assert caught.value.code == 2
    # The usage text names every control, so only the error line shows which rule refused.
    error = capsys.readouterr().err
    assert flag in error
    assert f"error: {message}\n" in error
    assert not (bench / "calls").exists()


def test_programmatic_controls_still_use_the_launch_policy(bench, plan):
    args = arguments("--bench", str(bench / "fake_bench.py"))
    args.repeats = 1
    with pytest.raises(SchemaError, match="--repeats"):
        bench_runner.run(args, plan["edits"], plan=plan)
    args.repeats = 2
    args.bench_args = "--device 8"
    with pytest.raises(SchemaError, match="--bench-args"):
        bench_runner.run(args, plan["edits"], plan=plan)
    assert not (bench / "calls").exists()


def test_refuse_an_illegal_edit_without_affecting_the_next(bench, plan):
    plan["edits"].insert(0, cases.edit(1, legal=False))
    records, environment = run(bench, plan, "--repeats", "2")
    assert [item["edit_id"] for item in records] == [edit["id"] for edit in plan["edits"]]
    assert [item["decision"] for item in records] == ["error", "win"]
    assert "not a legal runtime edit" in records[0]["detail"]
    assert len(calls(bench)) == 5
    assert environment["devices"] == [records[1]["device"]]


@pytest.mark.parametrize("stamped", [True, False], ids=["stamp line", "no stamp line"])
def test_columns_added_by_the_runtime_survive_without_a_python_schema(bench, plan, stamped):
    path = bench / "probe.csv"
    with path.open(newline="") as stream:
        stamp, columns, values = csv.reader(stream)
    position = columns.index("solution_index")
    columns.insert(position, "extra_device_option")
    values.insert(position, "001")
    with path.open("w", newline="") as stream:
        # A runtime that writes no "Git Version:" line still names its build in the row.
        csv.writer(stream).writerows([stamp, columns, values] if stamped else [columns, values])
    record = one(bench, plan)
    assert record["incumbent"]["columns"][position] == "extra_device_option"
    assert record["incumbent"]["values"] == values
    bench_runner.validate_record(record, plan["edits"][0], plan)


def test_replay_rejects_mismatched_launches_without_running_the_bench(bench, plan):
    record = one(bench, plan, "--bench-args=--initialization rand_int")
    edit = plan["edits"][0]
    (bench / "fake_bench.py").unlink()
    bench_runner.validate_record(record, edit, plan)
    for stage, flag, replacement in [
        ("probe", "--api_method", "cpp"),
        ("probe", "--requested_solution", "2"),
        ("baseline", "--algo_method", "heuristic"),
        ("baseline", "--api_method", "c"),
        ("baseline", "--initialization", "trig_float"),
        ("edited", "-m", "32"),
        ("edited", "--solution_index", str(edit["solution_index"])),
        ("edited", "--api_method", "mix"),
        ("edited", "--algo_method", "all"),
        ("edited", "--adaptive", "-i"),
        ("edited", "--transA", "T"),
        ("edited", "--beta", "1"),
    ]:
        changed = deepcopy(record)
        command = changed["commands"][stage]
        command[command.index(flag) + 1] = replacement
        with pytest.raises(SchemaError):
            bench_runner.validate_record(changed, edit, plan)
    assert len(calls(bench)) == 5


def test_replay_requires_exactly_one_edited_override(bench, plan):
    record = one(bench, plan)
    edit = plan["edits"][0]
    option = tunable_parameter(edit["param"]).bench_option
    target = str(edit["to"])
    baseline = record["commands"]["baseline"]
    for suffix in ([], [f"{option}={target}"], [option, target, option, target]):
        changed = deepcopy(record)
        changed["commands"]["edited"] = baseline + suffix
        with pytest.raises(SchemaError):
            bench_runner.validate_record(changed, edit, plan)
    for parameter in tunable_parameters().values():
        flag = parameter.bench_option
        for suffix in ([flag, target], [f"{flag}={target}"]):
            changed = deepcopy(record)
            for command in changed["commands"].values():
                command.extend(suffix)
            with pytest.raises(SchemaError):
                bench_runner.validate_record(changed, edit, plan)


def test_replay_checks_the_row_not_just_consistent_commands(bench, plan):
    record = one(bench, plan)
    edit = plan["edits"][0]
    for field, value in [
        ("solution_uid", "0uOther"),
        ("solution_name", ""),
        ("solution_index", edit["solution_index"]),
        ("kernel_names", ["other"]),
        ("columns", None),
        ("values", []),
    ]:
        changed = deepcopy(record)
        changed["incumbent"][field] = value
        with pytest.raises(SchemaError):
            bench_runner.validate_record(changed, edit, plan)
    for column, value in [
        ("m", "32"),
        ("b_type", "f32_r"),
        ("gcnArchName", "gfx950"),
        ("CUs", "0"),
        ("solution_index", "7"),
        ("solution_name", "other"),
        ("kernel_name", "other"),
        ("git_version", ""),
        ("complete", "0"),
        ("required_workspace", "999999999"),
    ]:
        changed = deepcopy(record)
        incumbent = changed["incumbent"]
        incumbent["values"][incumbent["columns"].index(column)] = value
        with pytest.raises(SchemaError):
            bench_runner.validate_record(changed, edit, plan)
    for field, value in [
        ("commands", {}),
        ("incumbent", None),
        ("verifier", "fixture"),
        ("edit_id", "other"),
    ]:
        with pytest.raises(SchemaError):
            bench_runner.validate_record({**record, field: value}, edit, plan)
    automatic = dict(edit, derived_changes={"AutoGSU": [-1, 2]})
    with pytest.raises(SchemaError, match="AutoGSU"):
        bench_runner.validate_record(record, automatic, dict(plan, compute_units=64))


def test_device_architecture_must_match_the_plan(bench, plan):
    plan["arch"] = "gfx950"
    record = one(bench, plan)
    assert record["decision"] == "skipped"
    assert "gfx950" in record["detail"] and "gfx1201" in record["detail"]
    assert len(calls(bench)) == 1


def test_malformed_probe_name_cannot_enter_the_report(bench, plan):
    replace(bench, "probe", "device", name=["other"])
    (failed,), environment = run(bench, plan)
    assert failed["decision"] == "error" and "device name" in failed["detail"]
    assert failed["device"] == dict(id="3", name=None)
    assert environment["devices"] == [failed["device"]]
    assert [call["stage"] for call in calls(bench)] == ["probe"]


def test_probe_without_a_device_name_keeps_the_discovered_one(bench, plan, monkeypatch):
    monkeypatch.setattr(
        scheduler, "detect_devices", lambda requested: [scheduler.Device("3", "Discovery name")]
    )
    for stage in ("probe", "baseline", "edited"):
        replace(bench, stage, "device", name=None)
    (timed,), environment = run(bench, plan, "--repeats", "2")
    assert timed["decision"] == "win"
    assert timed["device"] == dict(id="3", name="Discovery name")
    assert environment["devices"] == [timed["device"]]


def test_receipt_error_cannot_replace_the_measured_device_name(bench, plan, monkeypatch, tmp_path):
    monkeypatch.setattr(
        scheduler,
        "detect_devices",
        lambda requested: [scheduler.Device("3", "Discovery name")],
    )
    other = dict(plan["edits"][0], exact_index=1)
    other["id"] = edit_id(other, plan["source"])
    plan["edits"].append(other)
    directory = tmp_path / "receipts"
    directory.mkdir()
    (directory / f"{other['id']}.json").write_bytes(b"{}")
    (timed, failed), environment = run(bench, plan, "--repeats", "2", "--receipts", str(directory))
    assert failed["decision"] == "error" and failed["device"]["name"] == "Discovery name"
    assert timed["decision"] == "win"
    assert timed["device"]["name"] == capture(bench, "probe")["device"]["name"]
    assert environment["devices"] == [timed["device"]]


def test_only_timed_launches_determine_the_shared_build_and_device(bench, plan):
    timing = capture(bench, "baseline")["timing"]
    replace(bench, "edited", "timing", us=timing["us"] / 2, gflops=timing["gflops"] * 2)
    winner = one(bench, plan)
    assert winner["decision"] == "win"
    plan["edits"][0]["solution_id"] = "0uDifferent"
    declined = one(bench, plan)
    assert declined["decision"] == "skipped"
    declined["device"] = dict(id="4", name="Other GPU")
    incumbent = declined["incumbent"]
    for field, value in {
        "gcnArchName": "gfx950",
        "CUs": "38",
        "git_version": "other-build",
    }.items():
        incumbent["values"][incumbent["columns"].index(field)] = value

    for outcome in ("skipped", "error"):
        other = dict(declined, decision=outcome)
        summary = bench_runner._environment([other, winner], "digest")
        assert summary["devices"] == [other["device"], winner["device"]]
        assert summary["hipblaslt_build"] == "fixture-build"
        assert summary["gcn_arch_name"] == "gfx1201"
        assert summary["compute_units"] == 32

    other_timing = dict(winner, device=declined["device"], incumbent=incumbent)
    mixed = bench_runner._environment([winner, other_timing], "digest")
    assert mixed["hipblaslt_build"] is None
    assert mixed["gcn_arch_name"] is None
    assert mixed["compute_units"] is None


def test_fixture_is_always_a_preview(tmp_path, plan):
    path = tmp_path / "timings.json"
    pairs = [dict(baseline=10, edited=8)] * 2
    path.write_bytes(
        encode(dict(schema="kintsugi.fixture/1", cases={}, default=dict(pairs_us=pairs)))
    )
    args = arguments("--fixture", str(path))
    (record,), environment = bench_runner.run(args, plan["edits"], plan=plan)
    assert environment is None
    assert record["verifier"] == "fixture" and record["decision"] == "win"
    assert record["timing_status"] == dict(converged=0, stable=0, noisy=0)
    assert record["relaunches"] == 0
    assert record["repeats"] == 2 and record["pairs_us"] == pairs
    assert "incumbent" not in record and "device" not in record


def test_fixture_errors_are_local_to_the_edit(tmp_path, plan):
    path = tmp_path / "timings.json"
    second = cases.edit(1)
    plan["edits"].append(second)
    case = dict(pairs_us=[dict(baseline=10, edited=8)] * 2, bitwise_ok=False)
    path.write_bytes(encode(dict(schema="kintsugi.fixture/1", cases={second["id"]: case})))
    args = arguments("--fixture", str(path))
    records, _ = bench_runner.run(args, plan["edits"], plan=plan)
    assert [record["decision"] for record in records] == ["error", "loss"]
    assert "no fixture timings" in records[0]["detail"]
    assert records[1]["bitwise_ok"] is False


def save_receipt(path, saved):
    saved.pop("receipt_sha256")
    path.write_bytes(encode(dict(saved, receipt_sha256=sha256(encode(saved)))))


def test_resume_a_refused_edit_checks_commands_and_identity(bench, plan, tmp_path):
    directory = tmp_path / "receipts"
    flags = ["--receipts", str(directory)]
    refusal = refuse(
        bench,
        "edited",
        hipblas_status="HIPBLAS_STATUS_NOT_SUPPORTED",
        message="not available",
    )
    skipped = one(bench, plan, *flags)
    assert skipped["decision"] == "skipped"
    assert refusal["hipblas_status"] in skipped["detail"]
    assert refusal["message"] in skipped["detail"]
    assert set(skipped["commands"]) == {"probe", "baseline", "edited"}
    assert one(bench, plan, *flags) == skipped
    assert one(bench, plan, *flags, "--retry-errors") == skipped
    path = directory / f"{skipped['edit_id']}.json"
    saved = decode(path.read_bytes())
    for damage in (
        lambda record: record["commands"].pop("edited"),
        lambda record: record["commands"]["edited"].pop(),
        lambda record: record["incumbent"].update(solution_uid="0uOther"),
        lambda record: record.update(pairs_us=[]),
    ):
        damaged = deepcopy(saved)
        damage(damaged["record"])
        save_receipt(path, damaged)
        result = one(bench, plan, *flags)
        assert result["decision"] == "error" and "receipt" in result["detail"]
    assert [call["stage"] for call in calls(bench)] == ["probe", "baseline", "edited"]


def test_corrupt_payload_is_local_even_with_a_valid_checksum(bench, plan, tmp_path):
    directory = tmp_path / "receipts"
    flags = ["--repeats", "2", "--receipts", str(directory)]
    first = plan["edits"][0]
    second = dict(first, exact_index=1)
    second["id"] = edit_id(second, plan["source"])
    plan["edits"].append(second)
    original, environment = run(bench, plan, *flags)
    assert [item["decision"] for item in original] == ["win", "win"]
    assert run(bench, plan, *flags) == (original, environment)
    path = directory / f"{first['id']}.json"
    good = decode(path.read_bytes())

    def wrong_problem(record):
        edited = record["commands"]["edited"]
        edited[edited.index("-m") + 1] = "32"

    def wrong_controls(record):
        for command in record["commands"].values():
            command[command.index("--workspace") + 1] = "536870912"

    for damage, reason in [
        (lambda row: row.pop("device"), "device"),
        (lambda row: row["device"].update(id=[]), "device"),
        (lambda row: row.update(repeats=3), "controls"),
        (lambda row: row.update(relaunches=True), "relaunches"),
        (lambda row: row.update(relaunches=-1), "relaunches"),
        (lambda row: row.update(noise_floor_pct=True), "controls"),
        (lambda row: row.update(max_spread_pct=6), "controls"),
        (lambda row: row["timing_status"].update(stable=1), "timing"),
        (lambda row: row["timing_status"].update(noisy=True), "timing"),
        (lambda row: row.update(bitwise_ok="true"), "bitwise"),
        (lambda row: row.update(decision="loss"), "decision"),
        (lambda row: row.update(edited_median_us=1), "decision"),
        (lambda row: row["pairs_us"].pop(), "pairs"),
        (lambda row: row["incumbent"].update(solution_uid="0uOther"), "UID"),
        (lambda row: row["incumbent"].update(columns=[]), "cache"),
        (wrong_problem, "commands"),
        (wrong_controls, "controls"),
    ]:
        damaged = deepcopy(good)
        damage(damaged["record"])
        save_receipt(path, damaged)
        before = path.read_bytes()
        (failed, healthy), resumed_environment = run(bench, plan, *flags)
        assert failed["decision"] == "error" and reason in failed["detail"], failed
        assert healthy == original[1] and resumed_environment == environment
        assert path.read_bytes() == before
    assert len(calls(bench)) == 10


def test_resume_declined_and_failed_records_without_pairs(bench, plan, tmp_path):
    first = plan["edits"][0]
    first["solution_id"] = "0uDifferent"
    plan["edits"].append(cases.edit(1, legal=False))
    directory = tmp_path / "receipts"
    flags = ["--receipts", str(directory)]
    records, environment = run(bench, plan, *flags)
    assert [record["decision"] for record in records] == ["skipped", "error"]
    assert run(bench, plan, *flags) == (records, environment)
    path = directory / f"{first['id']}.json"
    saved = decode(path.read_bytes())
    saved["record"]["incumbent"]["values"].clear()
    save_receipt(path, saved)
    (failed, other), _ = run(bench, plan, *flags)
    assert failed["decision"] == "error" and "receipt" in failed["detail"]
    assert other == records[1]
    assert len(calls(bench)) == 1


# A probe that fails binds no incumbent, so its receipt holds the probe command alone.
@pytest.mark.parametrize("stage, launches", [("edited", 3), ("probe", 1)])
def test_resume_a_launch_failure_does_not_repeat_it(
    bench, plan, tmp_path, monkeypatch, stage, launches
):
    flags = ["--receipts", str(tmp_path / "receipts")]
    monkeypatch.setenv("FAKE_NONZERO", stage)
    failed = one(bench, plan, *flags)
    assert failed["decision"] == "error" and "exited 23" in failed["detail"]
    assert sorted(failed["commands"]) == sorted(["probe", "baseline", "edited"][:launches])
    assert (failed["incumbent"] is None) == (stage == "probe")
    monkeypatch.delenv("FAKE_NONZERO")
    assert one(bench, plan, *flags, "--retry-interrupted") == failed
    assert len(calls(bench)) == launches


def test_receipt_is_not_resumed_after_any_input_changed(bench, plan, tmp_path):
    """The plan, the bench and every control are inputs of a measurement. After a change the
    saved one is neither returned nor replaced, and nothing is launched."""
    directory = tmp_path / "receipts"
    flags = ["--receipts", str(directory)]
    measured = one(bench, plan, *flags)
    assert measured["decision"] == "win"
    receipt = directory / f"{measured['edit_id']}.json"
    saved = receipt.read_bytes()

    def refused(changed, *controls):
        record = one(bench, changed, *flags, *controls)
        return record["decision"] == "error" and "inputs digest mismatch" in record["detail"]

    for controls in (
        ["--repeats", "3"],
        ["--noise-floor-pct", "2"],
        ["--max-spread-pct", "4"],
        ["--timeout", "30"],
        ["--workspace", "4096"],
        ["--bench-args=--initialization rand_int"],
    ):
        assert refused(plan, *controls), controls
    assert refused(dict(plan, compute_units=64))
    script = bench / "fake_bench.py"
    build = script.read_bytes()
    script.write_bytes(build + b"# another build\n")
    assert refused(plan)
    script.write_bytes(build)
    assert one(bench, plan, *flags) == measured
    assert receipt.read_bytes() == saved and len(calls(bench)) == 5


def test_retry_errors_restarts_from_the_probe(bench, plan, tmp_path, monkeypatch):
    directory = tmp_path / "receipts"
    flags = ["--receipts", str(directory)]
    signal_exits(monkeypatch, {4: signal.SIGSEGV, 5: signal.SIGSEGV, 6: signal.SIGSEGV})
    failed = one(bench, plan, *flags)
    assert failed["decision"] == "error" and failed["relaunches"] == 2
    assert one(bench, plan, *flags) == failed
    fresh = one(bench, plan, *flags, "--retry-errors")
    assert fresh["decision"] == "win" and fresh["relaunches"] == 0
    assert len(fresh["pairs_us"]) == 2
    assert one(bench, plan, *flags, "--retry-errors") == fresh
    assert [call["stage"] for call in calls(bench)[6:]] == [
        "probe",
        "baseline",
        "edited",
        "baseline",
        "edited",
    ]
    saved = decode((directory / f"{fresh['edit_id']}.json").read_bytes())
    assert saved["attempts"] == 2 and saved["record"] == fresh


def test_retry_errors_does_not_overwrite_a_corrupt_failure(bench, plan, tmp_path, monkeypatch):
    directory = tmp_path / "receipts"
    flags = ["--receipts", str(directory)]
    monkeypatch.setenv("FAKE_NONZERO", "edited")
    failed = one(bench, plan, *flags)
    assert failed["decision"] == "error"
    path = directory / f"{failed['edit_id']}.json"
    saved = decode(path.read_bytes())
    saved["record"]["commands"]["edited"].pop()
    save_receipt(path, saved)
    corrupt = path.read_bytes()
    result = one(bench, plan, *flags, "--retry-errors")
    assert result["decision"] == "error" and "receipt" in result["detail"]
    assert path.read_bytes() == corrupt and len(calls(bench)) == 3


def test_interrupted_attempt_restarts_with_a_new_probe(bench, plan, tmp_path, monkeypatch):
    flags = ["--receipts", str(tmp_path / "receipts")]
    original = binding._elapsed

    def interrupt_after_baseline(result, *args):
        if any(result["applied"].values()):
            raise KeyboardInterrupt
        return original(result, *args)

    with monkeypatch.context() as patch:
        patch.setattr(binding, "_elapsed", interrupt_after_baseline)
        with pytest.raises(KeyboardInterrupt):
            one(bench, plan, *flags)
    stopped = one(bench, plan, *flags)
    assert stopped["decision"] == "error" and "--retry-interrupted" in stopped["detail"]
    assert one(bench, plan, *flags, "--retry-errors") == stopped
    assert len(calls(bench)) == 3
    fresh = one(bench, plan, *flags, "--retry-interrupted")
    assert fresh["decision"] == "win" and len(fresh["pairs_us"]) == 2
    assert [call["stage"] for call in calls(bench)[3:]] == [
        "probe",
        "baseline",
        "edited",
        "baseline",
        "edited",
    ]


def test_one_command_measures_and_writes_the_overlay(bench, plan, tmp_path, monkeypatch, capsys):
    """``run`` from the logic file to the overlay, with bench processes and no fixture. Only
    the planner, the scorer and device discovery are stood in for."""
    logic = tmp_path / "logic.yaml"
    logic.write_bytes(cases.LOGIC)
    planner = SimpleNamespace(plan_candidates=lambda path, *, compute_units, targets: plan)
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", planner)
    monkeypatch.setattr(
        OrigamiScorer,
        "predict",
        lambda self, request: cases.structural_predictions(request, lambda proposal: (10, 9)),
    )
    report, overlay = tmp_path / "report.json", tmp_path / "overlay.csv"
    options = ["--bench", bench / "fake_bench.py", "--devices", "3", "--repeats", "2"]
    command = ["run", "--logic", logic, *options, "--output", report, "--overlay", overlay]
    assert main(list(map(str, command))) == 0
    assert capsys.readouterr().out == (
        "1 candidate, 1 queued; measured 1: 1 win, 0 losses, 0 unresolved, 0 skipped, "
        "0 errors; 1 overlay row\n"
    )
    saved = decode(report.read_bytes())
    (record,), (row,) = saved["measurements"], saved["exported"]
    assert saved["verifier"] == record["verifier"] == "bench" and saved["exit_code"] == 0
    assert record["decision"] == "win" and len(record["pairs_us"]) == 2
    assert saved["environment"]["devices"] == [record["device"]]
    # The row carries the identity hipBLASLt loaded, the override and the measured time.
    assert row["solution_index"] == "26" and row["us"] == record["edited_median_us"]
    assert row[cases.NON_DIRECTIONAL.cache_column] == plan["edits"][0]["to"]
    assert row["measurement_sha256"] == sha256(encode(record))
    # The overlay holds that row, in the column order of the probe's cache file.
    header, values = overlay.read_text(encoding="utf-8").splitlines()
    written = dict(zip(header.strip().split(","), values.split(","), strict=True))
    assert list(written)[:3] == ["schema_version", "git_version", "transA"]
    assert written["overlay_checksum"] == row["overlay_checksum"]
    assert len(calls(bench)) == 5
    # The saved report replays to the same overlay without the bench.
    (bench / "fake_bench.py").unlink()
    again = tmp_path / "again.csv"
    assert main(["export", "--report", str(report), "--overlay", str(again)]) == 0
    assert again.read_bytes() == overlay.read_bytes()
