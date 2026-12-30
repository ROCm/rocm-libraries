# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The C++ cache reader consumes the same golden CSV as the Python exporter."""

import math
from pathlib import Path

import pytest

from .. import bench_runner, decision
from ..cache_export import cache_bytes, prepare_export, row_checksum, write_overlay
from ..cli import main
from ..queue import prioritize, validate_report
from ..schema import SchemaError, decode, encode, report_digest, sha256
from .cases import DIRECTIONAL, NON_DIRECTIONAL, candidates, edit, predictions

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "overlay_golden.csv"


def measured(parameter=DIRECTIONAL):
    """Real probe layout with a placeholder build stamp, synthetic UID, device and timings."""
    header, data = (FIXTURES / "probe.csv").read_text(encoding="utf-8").splitlines()
    columns = header.strip().split(",")
    values = data.split(",")
    probe = dict(zip(columns, values, strict=True))
    proposal = edit(17, parameter=parameter, before=4, rows=2048)
    proposal["problem"].update(n=2048, k=2048)
    plan = candidates(proposal)
    report = prioritize(plan, predictions(plan))
    device = dict(id="0", name="test device")
    incumbent = dict(
        columns=columns,
        values=values,
        solution_uid=proposal["solution_id"],
        solution_index=int(probe["solution_index"]),
        solution_name="test solution",
        kernel_names=[probe["kernel_name"]],
    )
    common = (
        "-m 2048 -n 2048 -k 2048 --batch_count 1 --transA N --transB N "
        "--a_type f16_r --b_type f16_r --c_type f16_r --d_type f16_r --compute_type f32_r "
        "--alpha 1 --beta 0 --c_equal_d --workspace 268435456 --output_json result.jsonl"
    ).split()
    probe_options = "--api_method c --algo_method heuristic --requested_solution 1 -j 0 -i 1"
    timing_options = (
        "--api_method cpp --algo_method index --solution_index 10710 --adaptive --use_gpu_timer"
    )
    baseline = common + timing_options.split()
    record = dict(
        schema="kintsugi.measurement/1",
        edit_id=proposal["id"],
        verifier="bench",
        decision="win",
        detail=None,
        pairs_us=[dict(baseline=10.0, edited=9.0) for _ in range(5)],
        baseline_median_us=10.0,
        edited_median_us=9.0,
        ln_ratio=math.log(0.9),
        sd_log=dict(baseline=0.0, edited=0.0),
        dispersion_log=0.0,
        noise_floor_pct=1.0,
        max_spread_pct=5.0,
        timing_status=dict(converged=10, stable=0, noisy=0),
        bitwise_ok=None,
        repeats=5,
        relaunches=0,
        device=device,
        incumbent=incumbent,
        commands=dict(
            probe=common + probe_options.split(),
            baseline=baseline,
            edited=[*baseline, parameter.bench_option, str(proposal["to"])],
        ),
    )
    report.update(
        measurements=[record],
        verifier="bench",
        noise_floor_pct=1.0,
        environment=dict(
            bench_sha256="c" * 64,
            hipblaslt_build=probe["git_version"],
            gcn_arch_name=probe["gcnArchName"],
            compute_units=int(probe["CUs"]),
            devices=[device],
        ),
    )
    report["report_sha256"] = report_digest(report)
    return report


def format_row(report):
    assert prepare_export([report]) == 0
    return report["exported"][0]


def untimed(outcome):
    report = measured(NON_DIRECTIONAL)
    record = report["measurements"][0]
    for name in (
        "pairs_us",
        "baseline_median_us",
        "edited_median_us",
        "ln_ratio",
        "sd_log",
        "dispersion_log",
    ):
        del record[name]
    record.update(
        decision=outcome,
        detail="edit unavailable",
        timing_status=dict(converged=0, stable=0, noisy=0),
    )
    report["report_sha256"] = report_digest(report)
    return report


def together(first, second):
    plan = candidates(*(report["candidates"][0]["edit"] for report in (first, second)))
    report = prioritize(plan, predictions(plan))
    report.update(
        verifier="bench",
        noise_floor_pct=1.0,
        measurements=first["measurements"] + second["measurements"],
        environment=first["environment"],
    )
    report["report_sha256"] = report_digest(report)
    return report


def test_golden_cache_handoff():
    report = measured()
    record = report["measurements"][0]
    row = format_row(report)
    assert row["measurement_sha256"] == sha256(encode(record))
    assert row["solution_uid"] == 849798722102
    assert row["solution_index"] == "10710" and row["required_workspace"] == "0"
    assert row["kernel_name"] == record["incumbent"]["kernel_names"][0]
    assert row["solution_name"] == ""
    assert row[DIRECTIONAL.cache_column] == DIRECTIONAL.neutral
    assert row[NON_DIRECTIONAL.cache_column] is None
    assert cache_bytes([row]) == GOLDEN.read_bytes()


def test_only_the_requested_cache_column_is_set():
    report = measured(NON_DIRECTIONAL)
    report["measurements"][0]["bitwise_ok"] = True
    row = format_row(report)
    assert row[DIRECTIONAL.cache_column] is None
    assert row[NON_DIRECTIONAL.cache_column] == NON_DIRECTIONAL.neutral
    header, values, *second = cache_bytes([row, row]).decode().splitlines()
    assert second == [header, values]
    parsed = dict(zip(header.strip().split(","), values.split(","), strict=True))
    assert parsed["bitwise_ok"] == "1" and parsed[DIRECTIONAL.cache_column] == ""


def test_preserve_an_unknown_key_column_without_copying_search_settings():
    report = measured()
    incumbent = report["measurements"][0]["incumbent"]
    incumbent["columns"].insert(3, "new_layout_field")
    incumbent["values"].insert(3, "003")
    row = format_row(report)
    assert list(row)[3] == "new_layout_field" and row["new_layout_field"] == "003"
    assert "budget_ms" not in row and "complete" not in row


@pytest.mark.parametrize(
    "where, name, invalid",
    [
        # The record is not the bench's, or its decision is not the one its timings give.
        ("record", "verifier", "fixture"),
        ("record", "decision", "loss"),
        ("record", "bitwise_ok", False),
        # The cache row of the probe is not the one the edit was bound to.
        ("row", "git_version", "other"),
        ("row", "gcnArchName", "gfx950"),
        ("row", "CUs", "1"),
        ("row", "m", "1"),
        ("row", "solution_index", "17"),
        ("row", "kernel_name", "other"),
        ("row", "required_workspace", "-1"),
        # The incumbent the probe selected cannot be replayed.
        ("incumbent", "solution_uid", None),
        ("incumbent", "solution_index", None),
        ("incumbent", "kernel_names", None),
    ],
)
def test_refuse_rows_that_do_not_replay_a_measured_win(where, name, invalid):
    report = measured()
    record = report["measurements"][0]
    incumbent = record["incumbent"]
    if where == "row":
        incumbent["values"][incumbent["columns"].index(name)] = invalid
    else:
        (record if where == "record" else incumbent)[name] = invalid
    with pytest.raises(SchemaError):
        format_row(report)


@pytest.mark.parametrize("bitwise_ok", [None, False])
def test_a_measured_loss_replays_and_exports_nothing(bitwise_ok):
    """Above, a decision that its timings contradict is refused. A loss that replays is left out."""
    report = measured()
    record = report["measurements"][0]
    if bitwise_ok is None:
        for pair in record["pairs_us"]:
            pair["edited"] = 11.0
    record.update(
        decision.decide(record["pairs_us"], record["noise_floor_pct"], bitwise_ok),
        bitwise_ok=bitwise_ok,
    )
    assert record["decision"] == "loss"
    assert prepare_export([report]) == 3 and not report["exported"]


def test_cache_rejects_corrupt_or_ambiguous_values():
    row = format_row(measured())
    with pytest.raises(SchemaError, match="changed cache row"):
        cache_bytes([dict(row, solution_index="0")])
    with pytest.raises(SchemaError, match="a bitwise failure cannot be exported"):
        cache_bytes([dict(row, bitwise_ok=False)])
    row["solution_name"] = "wrong,field"
    row["overlay_checksum"] = row_checksum(row)
    with pytest.raises(SchemaError, match="invalid cache cell"):
        cache_bytes([row])


@pytest.mark.parametrize(
    "fault",
    [
        "smaller problem",
        "wrong API",
        "wrong index",
        "override",
        "extra override",
        "no adaptive timing",
        "no probe",
    ],
)
def test_rechecksummed_measurement_must_replay_the_same_workload(fault):
    report = measured()
    commands = report["measurements"][0]["commands"]
    edited = commands["edited"]
    if fault == "smaller problem":
        edited[edited.index("-m") + 1] = "32"
    elif fault == "wrong API":
        edited[edited.index("--api_method") + 1] = "c"
    elif fault == "wrong index":
        edited[edited.index("--solution_index") + 1] = "13"
    elif fault == "override":
        edited[-1] = "13"
    elif fault == "extra override":
        commands["baseline"].append(f"{DIRECTIONAL.bench_option}=2")
    elif fault == "no adaptive timing":
        commands["baseline"].remove("--adaptive")
        edited.remove("--adaptive")
    else:
        commands["probe"] = ["--help"]
    report["report_sha256"] = report_digest(report)
    validate_report(report)
    with pytest.raises(SchemaError):
        prepare_export([report])
    assert not report["exported"]


@pytest.mark.parametrize("outcome", ["error", "skipped"])
def test_unmeasured_edit_cannot_export(tmp_path, outcome):
    report = untimed(outcome)
    destination = tmp_path / "empty.csv"
    assert prepare_export([report]) == 3
    write_overlay(destination, [report])
    assert not report["exported"] and not destination.exists()


def test_measurement_error_does_not_discard_another_reports_win(tmp_path):
    failed, success = tmp_path / "failed.json", tmp_path / "success.json"
    failed.write_bytes(encode(untimed("error")))
    success.write_bytes(encode(measured()))
    destination = tmp_path / "winners.csv"
    args = [
        "export",
        "--report",
        str(failed),
        "--report",
        str(success),
        "--overlay",
        str(destination),
    ]
    assert main(args) == 0
    assert destination.read_bytes() == GOLDEN.read_bytes()


@pytest.mark.parametrize("outcome", ["error", "skipped"])
def test_export_keeps_an_independent_win_in_the_same_queue(tmp_path, capsys, outcome):
    report = together(measured(), untimed(outcome))
    source, overlay = tmp_path / "measurements.json", tmp_path / "winners.csv"
    source.write_bytes(encode(report))
    assert main(["export", "--report", str(source), "--overlay", str(overlay)]) == 0
    assert overlay.read_bytes() == GOLDEN.read_bytes()
    output = capsys.readouterr()
    suffix = "1 skipped, 0 errors" if outcome == "skipped" else "0 skipped, 1 error"
    assert output.out.strip() == (
        "2 candidates, 2 queued; measured 2: 1 win, 0 losses, 0 unresolved, "
        f"{suffix}; 1 overlay row"
    )
    assert ("edit unavailable" in output.err) == (outcome == "error")


@pytest.mark.parametrize(
    "counts, suffix", [((0, 0), ""), ((1, 0), "; 1 relaunch"), ((1, 2), "; 3 relaunches")]
)
def test_summary_totals_relaunches_across_all_edits(tmp_path, capsys, counts, suffix):
    report = together(measured(), untimed("error"))
    for record, count in zip(report["measurements"], counts, strict=True):
        record["relaunches"] = count
    report["report_sha256"] = report_digest(report)
    source = tmp_path / "measurements.json"
    source.write_bytes(encode(report))
    assert main(["export", "--report", str(source)]) == 0
    assert capsys.readouterr().out.strip().endswith("1 overlay row" + suffix)


@pytest.mark.parametrize("invalid", [-1, True, "2"])
def test_refuse_malformed_relaunch_count(invalid):
    report = measured()
    report["measurements"][0]["relaunches"] = invalid
    with pytest.raises(SchemaError, match="relaunch"):
        prepare_export([report])


def test_replay_and_publish_only_one_win_per_full_key(tmp_path):
    reports = [measured(), measured(NON_DIRECTIONAL)]
    destination = tmp_path / "winners.csv"
    assert prepare_export(reports) == 0
    write_overlay(destination, reports)
    assert destination.read_bytes() == GOLDEN.read_bytes()
    assert len(reports[0]["exported"]) == 1 and not reports[1]["exported"]
    with pytest.raises(FileExistsError):
        write_overlay(destination, reports)
    again = tmp_path / "again.csv"
    replayed = decode(encode(reports))
    assert prepare_export(replayed) == 0
    write_overlay(again, replayed)
    assert again.read_bytes() == destination.read_bytes()
    # With two wins of one queue on the same key, the first in queue order is the row.
    queue = together(measured(), measured(NON_DIRECTIONAL))
    assert prepare_export([queue]) == 0
    assert cache_bytes(queue["exported"]) == GOLDEN.read_bytes()


def test_replay_does_not_trust_derived_metrics():
    report = measured()
    report["measurements"][0]["sd_log"]["edited"] = math.nextafter(0.0, 1.0)
    report["report_sha256"] = report_digest(report)
    with pytest.raises(SchemaError, match="timing pairs"):
        prepare_export([report])


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("max_spread_pct", None),
        ("max_spread_pct", False),
        ("max_spread_pct", 0),
        ("max_spread_pct", -1),
        ("timing_status", None),
        ("timing_status", {"converged": 10}),
        ("timing_status", dict(converged=9, stable=True, noisy=0)),
        ("timing_status", dict(converged=11, stable=-1, noisy=0)),
        ("timing_status", dict(converged=5, stable=0, noisy=0)),
        ("timing_status", dict(converged=10, stable=1, noisy=0)),
        ("timing_status", dict(converged=10, stable=0, noisy=0, unknown=1)),
        ("timing_status", dict(converged=9, stable=0, noisy=1)),
    ],
)
def test_win_requires_complete_stability_evidence(tmp_path, field, invalid):
    report = measured()
    record = report["measurements"][0]
    if invalid is None:
        del record[field]
    else:
        record[field] = invalid
    report["report_sha256"] = report_digest(report)
    source, overlay = tmp_path / "report.json", tmp_path / "overlay.csv"
    source.write_bytes(encode(report))
    assert main(["export", "--report", str(source), "--overlay", str(overlay)]) == 5
    assert not overlay.exists()


@pytest.mark.parametrize("series", ["baseline", "edited"])
def test_export_replays_the_recorded_spread_limit(series):
    report = measured()
    record = report["measurements"][0]
    record["timing_status"] = dict(converged=7, stable=3, noisy=0)
    pairs = record["pairs_us"]
    pairs[0][series] += 0.2
    record.update(decision.decide(pairs, record["noise_floor_pct"]))
    assert prepare_export([report]) == 0
    report["exported"] = []
    record["max_spread_pct"] = 0.5
    with pytest.raises(SchemaError):
        prepare_export([report])
    record.update(decision.decide(pairs, record["noise_floor_pct"], max_spread_pct=0.5))
    assert record["decision"] == "unresolved" and record["detail"]
    assert prepare_export([report]) == 3 and not report["exported"]
    record["detail"] = "Incorrect reason"
    with pytest.raises(SchemaError):
        prepare_export([report])


@pytest.mark.parametrize(
    "reason", ["noisy launch", "bimodal series", "noisy launch of a bimodal series"]
)
@pytest.mark.parametrize("separate", [True, False], ids=["two reports", "one queue"])
def test_unstable_edit_does_not_hide_an_independent_win(tmp_path, capsys, reason, separate):
    unstable = measured(NON_DIRECTIONAL)
    record = unstable["measurements"][0]
    if "noisy" in reason:
        record["timing_status"] = dict(converged=9, stable=0, noisy=1)
    if "bimodal" in reason:
        pairs = record["pairs_us"]
        for pair, baseline in zip(pairs, (20, 10, 20, 10, 20), strict=True):
            pair["baseline"] = baseline
    record.update(decision.replay(record))
    assert abs(record["ln_ratio"]) > record["dispersion_log"]
    assert record["decision"] == "unresolved" and record["detail"]
    # Each cause is named, and neither replaces the other.
    assert ("did not converge" in record["detail"]) == ("noisy" in reason)
    assert ("too unstable to compare" in record["detail"]) == ("bimodal" in reason)
    reports = [measured(), unstable] if separate else [together(measured(), unstable)]
    overlay = tmp_path / "overlay.csv"
    command = ["export", "--overlay", str(overlay)]
    for index, report in enumerate(reports):
        report["report_sha256"] = report_digest(report)
        source = tmp_path / f"report-{index}.json"
        source.write_bytes(encode(report))
        command.extend(["--report", str(source)])
    assert main(command) == 0
    output = capsys.readouterr().out
    assert "1 win, 0 losses" in output and "1 unresolved (1 unstable)" in output
    assert overlay.read_bytes() == cache_bytes([format_row(measured())])


@pytest.mark.parametrize(
    "fault", ["checksum", "latency", "measurement", "different edit", "duplicate"]
)
def test_saved_overlay_rows_must_match_verified_wins(tmp_path, fault):
    report = measured()
    row = format_row(report)
    if fault == "checksum":
        row["overlay_checksum"] = "0" * 16
    elif fault == "different edit":
        report["exported"] = [format_row(measured(NON_DIRECTIONAL))]
    elif fault == "duplicate":
        report["exported"].append(row)
    else:
        if fault == "latency":
            row["us"] = row["edited_median_us"] = 1
        else:
            row["measurement_sha256"] = "a" * 64
        row["overlay_checksum"] = row_checksum(row)
    report["report_sha256"] = report_digest(report)
    source, html, cache = tmp_path / "out.json", tmp_path / "out.html", tmp_path / "out.csv"
    source.write_bytes(encode(report))
    assert main(["visualize", "--report", str(source), "--output", str(html)]) == 5
    assert main(["export", "--report", str(source), "--overlay", str(cache)]) == 5
    assert not html.exists() and not cache.exists()


@pytest.mark.parametrize("count", [0, 1, 2])
def test_visualize_accepts_any_subset_of_winning_rows(tmp_path, count):
    other = measured(NON_DIRECTIONAL)
    incumbent = other["measurements"][0]["incumbent"]
    incumbent["columns"].insert(3, "new_layout_field")
    incumbent["values"].insert(3, "003")
    report = together(measured(), other)
    assert prepare_export([report]) == 0 and len(report["exported"]) == 2
    report["exported"] = report["exported"][2 - count :]
    report["report_sha256"] = report_digest(report)
    source, html = tmp_path / "report.json", tmp_path / "report.html"
    source.write_bytes(encode(report))
    assert main(["visualize", "--report", str(source), "--output", str(html)]) == 0
    assert html.exists()


@pytest.mark.parametrize("fault", ["record", "pair", "median", "device", "exit code"])
def test_visualize_checks_measurement_evidence_before_rendering(tmp_path, fault):
    report = measured()
    record = report["measurements"][0]
    if fault == "record":
        report["measurements"] = [None]
    elif fault == "pair":
        record["pairs_us"][0] = []
    elif fault == "median":
        record["edited_median_us"] = 1
    elif fault == "device":
        report["environment"]["devices"] = [None]
    else:
        report["exit_code"] = False
    report["report_sha256"] = report_digest(report)
    source, destination = tmp_path / "report.json", tmp_path / "report.html"
    source.write_bytes(encode(report))
    assert main(["visualize", "--report", str(source), "--output", str(destination)]) == 5
    assert not destination.exists()


def test_cli_benchmark_then_export_replays_the_golden(tmp_path, monkeypatch):
    expected = measured()
    proposal = expected["candidates"][0]["edit"]
    plan = candidates(proposal)
    queue = prioritize(plan, predictions(plan))
    queue["report_sha256"] = report_digest(queue)
    queued = tmp_path / "queue.json"
    queued.write_bytes(encode(queue))
    report = tmp_path / "report.json"
    overlay = tmp_path / "cache.csv"

    def measure(args, edits, *, plan):
        assert plan == candidates(proposal) and edits == [proposal]
        return expected["measurements"], expected["environment"]

    monkeypatch.setattr(bench_runner, "run", measure)
    assert main(["benchmark", "--report", str(queued), "--output", str(report)]) == 0
    assert report.read_bytes() == encode(expected)
    command = ["export", "--report", str(report), "--overlay", str(overlay)]
    assert main(command) == 0 and overlay.read_bytes() == GOLDEN.read_bytes()
    assert main(command) == 2 and overlay.read_bytes() == GOLDEN.read_bytes()


def test_cli_does_not_publish_if_the_report_cannot_be_saved(tmp_path):
    source = tmp_path / "measured.json"
    source.write_bytes(encode(measured()))
    destination = tmp_path / "overlay.csv"
    args = ["export", "--report", str(source), "--overlay", str(destination), "--output"]
    assert main([*args, str(tmp_path / "missing" / "output.json")]) == 2
    assert main([*args, str(source)]) == 2
    assert not destination.exists() and source.read_bytes() == encode(measured())


def test_multiple_reports_remain_replayable(tmp_path):
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    first.write_bytes(encode(measured()))
    second.write_bytes(encode(measured(NON_DIRECTIONAL)))
    bundle = tmp_path / "both.json"
    args = ["export", "--report", str(first), "--report", str(second), "--output", str(bundle)]
    assert main(args) == 0
    assert [len(report["exported"]) for report in decode(bundle.read_bytes())] == [1, 0]
    cache = tmp_path / "cache.csv"
    assert main(["export", "--report", str(bundle), "--overlay", str(cache)]) == 0
    assert cache.read_bytes() == GOLDEN.read_bytes()
