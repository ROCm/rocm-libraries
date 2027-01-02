# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for uhd_gen generate: corpus collection, labels and model emission."""
import copy
import json
import re
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
from uhd_gen.generate import (
    _catalog_label,
    collect_graph,
    feature_recipe,
    withheld_kernel_fields,
)
from uhd_gen.provenance import snapshot_provenance
from uhd_gen.tests.bench_stub import find_any_bench
from uhd_gen.tests.model_bin import ENCODING_FLAGS, encoding_of


def _cli():
    """uhd_gen's CLI entry point; skips if lightgbm or flatbuffers is missing."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    return main


def _page():
    return {
        "engine_id": 7,
        "graph_key": "graph",
        "graph_id": "graph",
        "device_id": "board",
        "device_arch": "gfx942",
        "problem_features": {"attention.query.dims[2]": 128, "graph.flops": 4e12},
        "device_features": {"device.cu_count": 120},
        "engine_descriptor_id": "13ab344f-4818-4772-bb8e-8e1441fec82c",
        "engine_name": "hipkernel:test",
        "candidates": [
            {
                "id": "kernel-a",
                "knob_settings": {"tile_m": 32},
                "kernel_features": {"kernel.tile_m": 32},
            }
        ],
        "total_count": 1,
        "next_offset": None,
    }


def _timing(page):
    candidate = page["candidates"][0]
    return {
        key: copy.deepcopy(page[key])
        for key in (
            "engine_id",
            "graph_key",
            "graph_id",
            "device_id",
            "device_arch",
            "engine_descriptor_id",
            "engine_name",
            "problem_features",
            "device_features",
        )
    } | {
        "results": [
            {
                "candidate_id": candidate["id"],
                "knob_settings": candidate["knob_settings"],
                "kernel_features": candidate["kernel_features"],
                "succeeded": True,
                "is_valid": True,
                "numerically_valid": True,
                "validation": "agrees_with_catalog: 2 of 2 cross-checked candidates produced this output",
                "robust_time_ms": 2.5,
                "min_time_ms": 2.0,
                "avg_time_ms": 2.6,
                "stddev_ms": 0.01,
                "iterations": 40,
            }
        ]
    }


def _sweep(page, *results):
    """A `--sweep --json` response: the enumerated catalog plus its timings."""
    response = copy.deepcopy(page)
    response["results"] = list(results) if results else [_timing(page)["results"][0]]
    return response


def _collect(monkeypatch, tmp_path, responses, calls=None):
    iterator = iter(responses)

    def _record(command, *args, **kwargs):
        if calls is not None:
            calls.append(command)
        return next(iterator)

    monkeypatch.setattr("uhd_gen.generate._run_json", _record)
    return collect_graph(
        ["hipdnn_bench", "--graph", "graph.json", "--engine-id", "7"],
        {},
        tmp_path,
        [],
        engine_descriptor_id="13ab344f-4818-4772-bb8e-8e1441fec82c",
    )


@pytest.mark.parametrize(
    "mutation,refusal",
    [
        ("candidate", "did not time exactly the catalog it reported"),
        ("knobs", "timed knobs did not resolve to the enrolled candidate"),
        ("kernel_features", "timing kernel metadata differs from enrolled candidate"),
        ("provenance", "swept engine does not own the recorded UED provenance"),
    ],
)
def test_timing_must_resolve_exact_enrolled_identity(
    monkeypatch, tmp_path, mutation, refusal
):
    page = _page()
    timed = _timing(page)
    if mutation == "provenance":
        page["engine_descriptor_id"] = "not-the-trained-engine"
    elif mutation == "candidate":
        timed["results"][0]["candidate_id"] = "kernel-b"
    elif mutation == "knobs":
        timed["results"][0]["knob_settings"] = {"tile_m": 64}
    else:
        timed["results"][0]["kernel_features"] = {"kernel.tile_m": 64}
    with pytest.raises(ValueError, match=refusal):
        _collect(monkeypatch, tmp_path, [_sweep(page, timed["results"][0])])


@pytest.mark.parametrize("reported", [2, None])
def test_catalog_rows_record_the_revision_their_page_reports(
    monkeypatch, tmp_path, reported
):
    """RFC 0019 §6.9: the plugin's candidate page names the feature semantics revision its
    problem features were computed at; each catalog row records it, or none."""
    page = _page()
    if reported is not None:
        page["feature_semantics_revision"] = reported
    row = _collect(monkeypatch, tmp_path, [_sweep(page)])[0][0]
    assert row["feature_semantics_revision"] == reported


def test_incomplete_enumeration_is_not_a_training_corpus(monkeypatch, tmp_path):
    page = _page()
    page["total_count"] = 2
    with pytest.raises(ValueError, match="truncation"):
        _collect(monkeypatch, tmp_path, [_sweep(page)])


def test_ambiguous_enrolled_tuple_is_rejected_before_timing(monkeypatch, tmp_path):
    page = _page()
    duplicate = copy.deepcopy(page["candidates"][0])
    duplicate["id"] = "kernel-b"
    page["candidates"].append(duplicate)
    page["total_count"] = 2
    with pytest.raises(ValueError, match="unique"):
        _collect(monkeypatch, tmp_path, [_sweep(page)])


def test_feature_suffixed_device_uses_bare_training_architecture(monkeypatch, tmp_path):
    page = _page()
    page["device_arch"] = "gfx942:sramecc+:xnack-"
    rows, _ = _collect(monkeypatch, tmp_path, [_sweep(page)])
    assert {row["arch"] for row in rows} == {"gfx942"}


def test_collected_rows_carry_the_noise_columns_and_the_calibrated_rate(
    monkeypatch, tmp_path
):
    """RFC 0019 §8.3 noise columns and the §11.1 calibrated score."""
    page = _page()
    row = _collect(monkeypatch, tmp_path, [_sweep(page)])[0][0]
    assert (row["stddevMs"], row["iters"]) == (0.01, 40)
    # graph.flops / (avgTimeMs * 1e9): §11.2 calibrates on the mean, not robust mean.
    assert row["tflops"] == pytest.approx(4e12 / (2.6 * 1e9))


@pytest.mark.parametrize("bench_timings", [0.0, None])
def test_a_candidate_that_did_not_run_has_no_timings(
    monkeypatch, tmp_path, bench_timings
):
    """A failed candidate is a failure, not also a measurement: a bench that wrote its
    timings as 0 (or null) yields a row with none, which the dataset reads as not run.
    """
    from uhd_gen.dataset.training_table import measurement_error

    page = _page()
    failed = _timing(page)["results"][0] | {
        "succeeded": False,
        "is_valid": False,
        "numerically_valid": None,
        "validation": "not_measured: the candidate did not run",
        "skip_reason": "config_not_applicable: engine declined or failed to run this "
        "configuration",
        "robust_time_ms": bench_timings,
        "min_time_ms": bench_timings,
        "avg_time_ms": bench_timings,
        "stddev_ms": bench_timings,
        "iterations": 0,
    }
    row = _collect(monkeypatch, tmp_path, [_sweep(page, failed)])[0][0]
    assert [row[c] for c in ("robustMeanMs", "minTimeMs", "avgTimeMs", "stddevMs")] == [
        None
    ] * 4
    assert "tflops" not in row or row["tflops"] is None
    assert measurement_error(row) == "invalid"


def test_moving_the_stage_rewrites_its_own_records_and_leaves_bench_output_alone(
    tmp_path,
):
    """A crashed graph can leave its bench stdout empty; moving the stage still succeeds."""
    from uhd_gen.generate import _relocate_stage

    stage = tmp_path / ".uhd-generate-1"
    (stage / "commands").mkdir(parents=True)
    (stage / "commands" / "000003.stdout.json").write_text("", encoding="utf-8")
    (stage / "generation_manifest.json").write_text(
        json.dumps({"model_dir": str(stage / "model")}), encoding="utf-8"
    )
    final = tmp_path / "out"
    _relocate_stage(stage, final)
    manifest = json.loads(
        (stage / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest == {"model_dir": str(final / "model")}
    assert (stage / "commands" / "000003.stdout.json").read_text(encoding="utf-8") == ""


def test_renaming_the_stage_rides_out_a_transient_windows_lock(monkeypatch, tmp_path):
    """WinError 5 from a scanner holding a just-written stage file is retried."""
    from uhd_gen.generate import _rename_stage

    stage = tmp_path / ".uhd-generate-1"
    stage.mkdir()
    (stage / "generation_manifest.json").write_text("{}", encoding="utf-8")
    real_rename = Path.rename
    attempts = []

    def flaky_rename(self, target):
        attempts.append(target)
        if len(attempts) < 3:
            raise PermissionError(5, "Access is denied")
        return real_rename(self, target)

    delays = []
    monkeypatch.setattr(Path, "rename", flaky_rename)
    monkeypatch.setattr("uhd_gen.generate.time.sleep", delays.append)
    final = tmp_path / "out"
    _rename_stage(stage, final)
    assert (final / "generation_manifest.json").exists()
    assert not stage.exists()
    assert delays == [0.001, 0.01]


def test_renaming_the_stage_gives_up_on_a_lock_that_outlasts_the_retries(
    monkeypatch, tmp_path
):
    """A persistent PermissionError still fails, leaving the stage preserved."""
    from uhd_gen.generate import _rename_stage

    stage = tmp_path / ".uhd-generate-1"
    stage.mkdir()
    attempts = []

    def locked_rename(self, target):
        attempts.append(target)
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(Path, "rename", locked_rename)
    monkeypatch.setattr("uhd_gen.generate.time.sleep", lambda delay: None)
    with pytest.raises(PermissionError):
        _rename_stage(stage, tmp_path / "out")
    assert len(attempts) == 5
    assert stage.exists()


def test_an_engine_that_publishes_no_work_count_gets_no_fabricated_throughput(
    monkeypatch, tmp_path
):
    """§8.3: `tflops` is derived from a declared FLOP count or it is absent."""
    page = _page()
    page["problem_features"].pop("graph.flops")
    row = _collect(monkeypatch, tmp_path, [_sweep(page)])[0][0]
    assert "tflops" not in row


def test_a_collected_corpus_activates_the_evaluate_noise_band(monkeypatch, tmp_path):
    """§8.5: `evaluate` keys the noise band on the `stddevMs`/`iters` columns."""
    import pandas as pd
    from uhd_gen.evaluate import evaluate_corpus

    page = _page()
    second = {
        "id": "kernel-b",
        "knob_settings": {"tile_m": 64},
        "kernel_features": {"kernel.tile_m": 64},
    }
    first_result = _timing(page)["results"][0]
    second_result = copy.deepcopy(first_result)
    second_result.update(
        candidate_id="kernel-b",
        knob_settings={"tile_m": 64},
        kernel_features={"kernel.tile_m": 64},
        robust_time_ms=2.51,
        min_time_ms=2.01,
        avg_time_ms=2.61,
    )
    page["candidates"].append(second)
    page["total_count"] = 2
    rows, _ = _collect(
        monkeypatch, tmp_path, [_sweep(page, first_result, second_result)]
    )

    report = evaluate_corpus(
        pd.DataFrame(rows),
        lambda frame: frame["avgTimeMs"].to_numpy(dtype=float),
        target="avgTimeMs",
        objective="min",
        eval_fraction=1.0,
    ).report
    assert report["ties"]["noise_band_applied"] is True
    assert "standard errors" in report["ties"]["policy"]


def test_a_numerically_invalid_candidate_keeps_its_row_but_loses_its_timing(
    monkeypatch, tmp_path
):
    """RFC 0019 §13.2: keep the failure for learning, but never its (fast) timing."""
    page = _page()
    timed = _timing(page)
    timed["results"][0].update(
        numerically_valid=False,
        validation="output_mismatch: tensor 'Y' element 2 is 9.9e+01",
    )
    row = _collect(monkeypatch, tmp_path, [_sweep(page, timed["results"][0])])[0][0]

    assert row["numerically_valid"] is False
    assert row["validation"].startswith("output_mismatch")
    assert [
        row[column] for column in ("robustMeanMs", "minTimeMs", "avgTimeMs", "stddevMs")
    ] == [None] * 4
    # A throughput would leak the suppressed time under another column.
    assert "tflops" not in row
    assert (row["kernel"], row["benchmark"], row["succeeded"], row["is_valid"]) == (
        "kernel-a",
        "graph",
        True,
        True,
    )


def test_an_undecided_verdict_is_carried_rather_than_treated_as_correct(
    monkeypatch, tmp_path
):
    """A null verdict (e.g. no reference to compare) keeps its timing and stays null."""
    page = _page()
    timed = _timing(page)
    timed["results"][0].update(
        numerically_valid=None, validation="no_reference: one candidate ran"
    )
    row = _collect(monkeypatch, tmp_path, [_sweep(page, timed["results"][0])])[0][0]

    assert row["numerically_valid"] is None
    assert row["robustMeanMs"] == 2.5


@pytest.mark.parametrize("missing", ["numerically_valid", "validation"])
def test_a_benchmark_that_records_no_verdict_is_refused(monkeypatch, tmp_path, missing):
    """§13.2: a missing verdict is refused, not defaulted to True or None."""
    page = _page()
    timed = _timing(page)
    timed["results"][0].pop(missing)
    with pytest.raises(ValueError, match="numerical-validation verdict"):
        _collect(monkeypatch, tmp_path, [_sweep(page, timed["results"][0])])


def test_every_candidate_is_timed_by_one_invocation_per_graph(monkeypatch, tmp_path):
    """RFC 0019 §13.2: one sweep process amortises load, build and compilation."""
    page = _page()
    second = {
        "id": "kernel-b",
        "knob_settings": {"tile_m": 64},
        "kernel_features": {"kernel.tile_m": 64},
    }
    page["candidates"].append(second)
    page["total_count"] = 2
    first_result = _timing(page)["results"][0]
    second_result = copy.deepcopy(first_result)
    second_result.update(
        candidate_id="kernel-b",
        knob_settings={"tile_m": 64},
        kernel_features={"kernel.tile_m": 64},
    )

    calls = []
    rows, _ = _collect(
        monkeypatch, tmp_path, [_sweep(page, first_result, second_result)], calls
    )

    assert len(calls) == 1
    assert [row["kernel"] for row in rows] == ["kernel-a", "kernel-b"]
    assert "--sweep" in calls[0] and "--json" in calls[0]
    # The sweep is not pinned to a single candidate's knobs.
    assert "--knob" not in calls[0]


def test_a_sweep_that_times_fewer_candidates_than_it_enumerated_is_not_a_corpus(
    monkeypatch, tmp_path
):
    """A partial sweep would silently drop rows, so it is refused."""
    page = _page()
    page["candidates"].append(
        {
            "id": "kernel-b",
            "knob_settings": {"tile_m": 64},
            "kernel_features": {"kernel.tile_m": 64},
        }
    )
    page["total_count"] = 2
    only_one = _timing(page)["results"][0]

    with pytest.raises(
        ValueError, match="whole catalog|exactly the catalog it reported"
    ):
        _collect(monkeypatch, tmp_path, [_sweep(page, only_one)])


def _catalog(**columns):
    return pd.DataFrame(
        {"robustMeanMs": [2.5, 3.0], "avgTimeMs": [2.6, 3.1], **columns}
    )


def test_each_catalog_metric_takes_its_own_label_and_is_calibrated_on_the_mean():
    """RFC 0019 §13.4: `tflops` is FLOPs over avgTimeMs; `time` is avgTimeMs."""
    usable = _catalog(tflops=[1.5, 1.3])
    assert _catalog_label("tflops", usable, False, "sort_kernel_catalog") == (
        "tflops",
        "tflops",
        True,
        "avgTimeMs",
    )
    assert _catalog_label("time", usable, False, "sort_kernel_catalog") == (
        "time",
        "avgTimeMs",
        True,
        "avgTimeMs",
    )


def test_an_unpublished_work_count_falls_back_only_when_no_metric_was_asked_for():
    """Without graph.flops, only a run with no explicit metric falls back to
    robustMeanMs; an explicit `tflops` is an error."""
    usable = _catalog()
    assert _catalog_label("tflops", usable, True, "sort_kernel_catalog") == (
        None,
        "robustMeanMs",
        False,
        "robustMeanMs",
    )
    with pytest.raises(ValueError, match="graph.flops"):
        _catalog_label("tflops", usable, False, "sort_kernel_catalog")


UED = "6d2b90f4-8c15-4a37-9e58-04b7c3fa1d62"
KMD = "3f8a1c07-52d9-4e61-b0a4-9c7d61e2830f"


def _immediate_bench(
    monkeypatch,
    provenance,
    *,
    flops=True,
    declared=None,
    broken=(),
    wrong=(),
    engine="provider:engine7",
):
    """A `--collect-immediate` stand-in; returns the metrics it was asked for, in order.

    `declared` maps metric -> binding.uhd_id; graph ids in `broken` crash the bench and
    those in `wrong` fail validation.
    """
    requested = []

    def bench(command, environment, log_dir, ordinal, commands, timeout=None):
        commands.append({"argv": command})
        metric = command[command.index("--ranking-metric") + 1]
        requested.append(metric)
        graph = json.loads(
            Path(command[command.index("--graph") + 1]).read_text(encoding="utf-8")
        )
        if graph["id"] in broken:
            raise ValueError("hipdnn_bench failed (-11): segmentation fault")
        # A `time` request lets the engine's time ranker pick a faster kernel.
        average = (1.0 + graph["size"] / 10) * (0.8 if metric == "time" else 1.0)
        # Shaped like EnginePredictor/GenericEngine's binding output.
        binding = {
            "engine": engine,
            "role": "predict_engine",
            "arch": "gfx942",
            "metric": metric,
            "selector_revision": "provider-1",
            "trained_against": {"selector_revision": "provider-1", **provenance},
        }
        if declared and metric in declared:
            binding["uhd_id"] = declared[metric]
        features = {
            "graph.nodes[0].dy.dims[0]": graph["size"] + 1,
            "device.cu_count": 120,
        }
        if flops:
            features["graph.flops"] = 2e9 * (graph["size"] + 1)
        response = {
            "engine_id": 7,
            "engine_name": engine,
            "graph_id": graph["id"],
            "graph_key": graph["id"],
            "device_id": "board",
            "arch": "gfx942",
            "metric": metric,
            "binding": binding,
            "features": features,
            "avgTimeMs": average,
            "robustMeanMs": average * 0.9,
            "stddevMs": 0.01,
            "iters": 30,
            "is_valid": True,
            "selection_mode": "immediate",
            "timing_statistic": "robustMeanMs",
        }
        if graph["id"] in wrong:
            response.update(
                numerically_valid=False, validation="output_mismatch: wrong output"
            )
        return response

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    find_any_bench(monkeypatch)
    return requested


def _graphs(root, count=16):
    root.mkdir()
    for index in range(count):
        (root / f"{index}.json").write_text(
            json.dumps({"id": f"graph-{index}", "size": index}), encoding="utf-8"
        )
    return root


def _ued_tree(root):
    root.mkdir()
    (root / "engine.ued.json").write_text(
        json.dumps(
            {"version": "1.0", "id": UED, "name": "provider:engine7", "metadata": KMD}
        ),
        encoding="utf-8",
    )
    (root / "metadata.kmd.json").write_text(
        json.dumps({"version": "1.0", "id": KMD}), encoding="utf-8"
    )
    return root


def _l1_args(graphs, tree, output, evaluator, *extra, features="graph.flops"):
    return [
        "generate",
        "--graphs",
        str(graphs),
        "--descriptor-tree",
        str(tree),
        "--engine-id",
        "7",
        "--role",
        "predict_engine",
        "--features",
        features,
        "--num-boost-round",
        "4",
        "--early-stopping",
        "2",
        "--eval-fraction",
        "0.25",
        "--arch",
        "gfx942",
        "--feature-evaluator",
        evaluator,
        "--output-dir",
        str(output),
        *extra,
    ]


def test_a_run_that_trained_several_metrics_converts_into_a_dataset(
    monkeypatch, tmp_path, evaluator
):
    """`dataset add --generation` reads a multi-metric folder, which holds a corpus file per
    metric and no corpus.json."""
    from uhd_gen.dataset import store

    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _immediate_bench(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    common = _l1_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    assert main([*common, "--metric", "tflops", "--metric", "time"]) == 0
    assert not (output / "corpus.json").exists()

    entry, rows = store.from_generation(output)
    assert entry["sources"] == ["tflops", "time"] and entry["collected_at"]
    assert store.add(tmp_path / "ds", entry, rows)["rows"] == 32


def test_one_generate_run_emits_and_installs_one_l1_model_per_metric(
    monkeypatch, tmp_path, evaluator
):
    """Each metric is measured, trained and installed separately; both are kept."""
    main = _cli()

    tree = _ued_tree(tmp_path / "descriptors")
    requested = _immediate_bench(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    common = _l1_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    # One bare id cannot name two UHDs.
    assert main([*common, "--metric", "tflops", "time", "--uhd-id", UED]) == 1
    assert not requested
    assert main([*common, "--metric", "tflops", "--metric", "time"]) == 0

    assert requested.count("tflops") == requested.count("time") == 16
    tflops_corpus = json.loads(
        (output / "corpus_tflops.json").read_text(encoding="utf-8")
    )
    time_corpus = json.loads((output / "corpus_time.json").read_text(encoding="utf-8"))
    assert time_corpus[0]["avgTimeMs"] == pytest.approx(
        0.8 * tflops_corpus[0]["avgTimeMs"]
    )
    emitted = {}
    for metric, objective in (("tflops", "max"), ("time", "min")):
        uhd = json.loads(
            (output / f"model_{metric}" / "heuristic.uhd.json").read_text(
                encoding="utf-8"
            )
        )
        report = json.loads(
            (output / f"model_{metric}" / "eval_report.json").read_text(
                encoding="utf-8"
            )
        )
        assert (
            uhd["score"]["metric"],
            uhd["score"]["calibrated"],
            uhd["objective"],
        ) == (metric, True, objective)
        assert (report["metric"], report["objective"]) == (metric, objective)
        emitted[metric] = uhd["id"]
    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert [model["metric"] for model in manifest["models"]] == ["tflops", "time"]
    ued = json.loads((tree / "engine.ued.json").read_text(encoding="utf-8"))
    assert ued["predict_engine"] == {"gfx942": [emitted["tflops"], emitted["time"]]}


@pytest.mark.parametrize(("flags", "written"), ENCODING_FLAGS)
def test_generate_writes_the_encoding_its_flags_ask_for(
    monkeypatch, tmp_path, evaluator, flags, written
):
    """generate trains through `train`, so it takes and passes on the same flags."""
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _immediate_bench(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    common = _l1_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    assert main([*common, "--metric", "tflops", *flags]) == 0
    assert encoding_of(output / "model" / "model.bin") == written


TFLOPS_ID = "c47e1b3a-8f60-4a92-b5d4-1e08c9a27f63"
TIME_ID = "30284ebe-6e15-4f8e-968d-09f92d8a9480"


def test_an_opaque_time_model_over_a_corpus_without_flops_skips_one_bad_graph(
    monkeypatch, tmp_path, evaluator
):
    """L1 `time` needs no FLOP count, a crashing graph within budget is skipped, and an
    engine with no UED uses the provider-declared id."""
    main = _cli()

    tree = tmp_path / "descriptors"
    tree.mkdir()
    _immediate_bench(
        monkeypatch,
        {"selector_revision": "provider-1"},
        flops=False,
        declared={"time": TIME_ID},
        broken={"graph-3"},
        engine="MIOPEN_ENGINE",
    )
    output = tmp_path / "out"
    assert (
        main(
            _l1_args(
                _graphs(tmp_path / "graphs", 20),
                tree,
                output,
                evaluator,
                "--metric",
                "time",
                "--engine",
                "MIOPEN_ENGINE",
                "--max-graph-failures",
                "0.1",
                features="graph.nodes[0].dy.dims[0]",
            )
        )
        == 0
    )

    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    [failure] = manifest["failed_graphs"]
    assert (
        failure["source"].endswith("3.json")
        and "segmentation fault" in failure["error"]
    )
    assert "graph-3" not in {
        row["benchmark"]
        for row in json.loads((output / "corpus.json").read_text(encoding="utf-8"))
    }
    assert (
        json.loads(
            (output / "model" / "heuristic.uhd.json").read_text(encoding="utf-8")
        )["id"]
        == TIME_ID
    )
    [installed] = tree.rglob("*.uhd.json")
    assert json.loads(installed.read_text(encoding="utf-8"))["id"] == TIME_ID


@pytest.mark.parametrize("collect_only", [False, True])
def test_graph_failures_over_the_budget_fail_the_run_and_keep_what_measured(
    monkeypatch, tmp_path, evaluator, caplog, collect_only, capsys
):
    """The run fails listing the failures; the graphs that did measure train later, from
    the collection the run kept, without the bench."""
    from uhd_gen.dataset import store

    tree = _ued_tree(tmp_path / "descriptors")
    _immediate_bench(
        monkeypatch, snapshot_provenance(tree), broken={"graph-3", "graph-4"}
    )
    main = _cli()
    graphs = _graphs(tmp_path / "graphs")
    extra = ["--max-graph-failures", "0.1"] + (
        ["--collect-only"] if collect_only else []
    )
    assert main(_l1_args(graphs, tree, tmp_path / "out", evaluator, *extra)) == 1
    assert (
        "2 of 16 graph(s) failed" in caplog.text
        and "3.json" in caplog.text
        and "4.json" in caplog.text
    )
    assert not (tmp_path / "out").exists()

    [stage] = tmp_path.glob(".uhd-generate-*")
    manifest = json.loads(
        (stage / "collection_manifest.json").read_text(encoding="utf-8")
    )
    assert sorted(Path(f["source"]).name for f in manifest["failed_graphs"]) == [
        "3.json",
        "4.json",
    ]

    def bench(*args, **kwargs):
        pytest.fail("training a kept collection ran the bench")

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    dataset = tmp_path / "kept.dataset"
    store.add(dataset, *store.from_collection(stage))
    arguments = _l1_args(graphs, tree, tmp_path / "trained", evaluator, "--no-promote")
    position = arguments.index("--graphs")
    arguments[position : position + 2] = ["--dataset", str(dataset)]
    capsys.readouterr()
    assert main(arguments) == 0
    # The model's final directory, not the stage it was trained in before the rename.
    hints = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Install:")
    ]
    assert hints and all(".uhd-generate-" not in hint for hint in hints), hints
    assert f"--model-dir {tmp_path / 'trained'}" in hints[0]
    corpus = json.loads(
        (tmp_path / "trained" / "corpus.json").read_text(encoding="utf-8")
    )
    assert {row["benchmark"] for row in corpus} == {
        f"graph-{index}" for index in range(16)
    } - {"graph-3", "graph-4"}


def test_an_l1_measurement_cannot_inherit_a_benchmarking_override(
    monkeypatch, tmp_path
):
    """HIPDNN_FORCE_BENCHMARKING overrides the bench's global.benchmarking=0, and a winner
    record in the caller's HIPDNN_CACHE_DIR outranks the engine's own pick, so an L1 label
    would otherwise be a searched or recorded kernel. HIPDNN_LOG_FILE would hide the
    runtime's lines from the bench's stderr."""
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "1")
    monkeypatch.setenv("HIPDNN_CACHE_DIR", str(tmp_path / "caller_cache"))
    monkeypatch.setenv("HIPDNN_LOG_FILE", str(tmp_path / "caller.log"))
    seen = []

    def bench(command, environment, *args, **kwargs):
        seen.append(environment.get("HIPDNN_FORCE_BENCHMARKING"))
        cache = environment.get("HIPDNN_CACHE_DIR")
        assert cache and cache != str(tmp_path / "caller_cache")
        assert not any(Path(cache).iterdir()), "the bench's cache starts empty"
        assert "HIPDNN_LOG_FILE" not in environment
        raise ValueError("stop after observing the child environment")

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    find_any_bench(monkeypatch)
    arguments = [
        "generate",
        "--graphs",
        str(_graphs(tmp_path / "graphs", 1)),
        "--descriptor-tree",
        str(tree),
        "--engine-id",
        "7",
        "--role",
        "predict_engine",
        "--output-dir",
        str(tmp_path / "out"),
    ]
    assert main(arguments) == 1
    assert seen == ["0"]


@pytest.mark.parametrize(
    "requested,declared,message",
    [
        ([], None, "--uhd-id time=<uuid>"),
        ([f"time={TFLOPS_ID}"], {"time": TIME_ID}, "contradicts"),
    ],
)
def test_an_opaque_engine_is_never_trained_under_an_undeclared_id(
    monkeypatch, tmp_path, evaluator, caplog, requested, declared, message
):
    """Refused after the first graph, not after the whole corpus has been measured."""
    main = _cli()

    tree = tmp_path / "descriptors"
    tree.mkdir()
    calls = _immediate_bench(
        monkeypatch,
        {"selector_revision": "provider-1"},
        declared=declared,
        engine="MIOPEN_ENGINE",
    )
    uhd_ids = [argument for value in requested for argument in ("--uhd-id", value)]
    assert (
        main(
            _l1_args(
                _graphs(tmp_path / "graphs"),
                tree,
                tmp_path / "out",
                evaluator,
                "--metric",
                "time",
                *uhd_ids,
            )
        )
        == 1
    )
    assert message in caplog.text
    assert len(calls) == 1


def test_l1_generation_never_trains_on_picks_checked_wrong(
    monkeypatch, tmp_path, evaluator, caplog
):
    """§13.2: all picks invalid means no labels; the staged measurements keep verdicts."""
    main = _cli()

    tree = _ued_tree(tmp_path / "descriptors")
    _immediate_bench(
        monkeypatch,
        snapshot_provenance(tree),
        wrong={f"graph-{index}" for index in range(16)},
    )
    output = tmp_path / "out"
    assert (
        main(
            _l1_args(
                _graphs(tmp_path / "graphs"), tree, output, evaluator, "--no-promote"
            )
        )
        == 1
    )
    assert "no successful valid timings" in caplog.text
    assert not output.exists()
    [stage] = tmp_path.glob(".uhd-generate-*")
    corpus = json.loads((stage / "measurements.json").read_text(encoding="utf-8"))
    assert len(corpus) == 16
    assert all(
        row["numerically_valid"] is False
        and row["validation"] == "output_mismatch: wrong output"
        and row["avgTimeMs"] is None
        for row in corpus
    )


@pytest.mark.parametrize("role", ["predict_engine", "sort_kernel_catalog"])
def test_the_measured_tree_is_the_only_descriptor_root_the_bench_sees(
    monkeypatch, tmp_path, role
):
    """The loader keeps the first definition of an id across roots, so inherited roots
    must not shadow the tree (L1) or its collection copy (L2)."""
    main = _cli()

    tree = _ued_tree(tmp_path / "descriptors")
    kmd = tree / "metadata.kmd.json"
    kmd.write_text(
        json.dumps(
            {"version": "1.0", "id": KMD, "fields": [{"name": "tile_m", "type": "int"}]}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HIPDNN_DESCRIPTOR_DIR", str(tmp_path / "earlier"))
    monkeypatch.setenv("HIPDNN_DESCRIPTOR_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("HIPDNN_DESCRIPTOR_PATH", str(tmp_path / "additive"))
    seen = []

    def bench(command, environment, *args, **kwargs):
        seen.append(dict(environment))
        raise ValueError("stop after observing the child environment")

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    find_any_bench(monkeypatch)
    arguments = [
        "generate",
        "--graphs",
        str(_graphs(tmp_path / "graphs", 1)),
        "--descriptor-tree",
        str(tree),
        "--engine-id",
        "7",
        "--role",
        role,
        "--arch",
        "gfx942",
        "--output-dir",
        str(tmp_path / "out"),
    ]
    assert main(arguments) == 1

    [environment] = seen
    assert "HIPDNN_DESCRIPTOR_PATH" not in environment
    assert "HIPDNN_DESCRIPTOR_RUNTIME_DIR" not in environment
    root = Path(environment["HIPDNN_DESCRIPTOR_DIR"])
    if role == "predict_engine":
        assert root == tree.resolve()
    else:
        assert root.name == "collection_descriptors" and root.parent.name.startswith(
            ".uhd-generate-"
        )


def _corpus_root(root):
    """Mimics `hipdnn_corpus_gen --output`: graphs/ beside manifest.json."""
    (root / "graphs").mkdir(parents=True)
    rows = []
    for index in range(3):
        (root / "graphs" / f"conv_{index}.json").write_text(
            json.dumps({"id": f"g{index}"}), encoding="utf-8"
        )
        rows.append(
            {
                "benchmark": f"g{index}",
                "name": f"conv_{index}",
                "file": f"graphs/conv_{index}.json",
            }
        )
    (root / "graphs" / "stray.json").write_text("{}", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps({"tool": "hipdnn_corpus_gen", "graphs": rows}), encoding="utf-8"
    )
    return root


def test_a_corpus_root_is_read_through_its_manifest_graph_list(tmp_path):
    """The manifest, not a directory walk, lists the graphs; it is never one itself."""
    from uhd_gen.generate import discover_graphs

    root = _corpus_root(tmp_path / "corpus")
    expected = [
        (root / "graphs" / f"conv_{index}.json").resolve() for index in range(3)
    ]
    assert discover_graphs([str(root)]) == expected
    assert discover_graphs([str(root / "manifest.json")]) == expected
    assert all(
        path.name != "manifest.json" for path in discover_graphs([str(tmp_path)])
    )


def test_a_manifest_listing_a_missing_graph_is_refused(tmp_path):
    from uhd_gen.generate import discover_graphs

    root = _corpus_root(tmp_path / "corpus")
    (root / "graphs" / "conv_1.json").unlink()
    with pytest.raises(ValueError, match="conv_1.json"):
        discover_graphs([str(root)])


#: gfx950 attention: the collection UED exposes every KMD field, the shipping UED one
#: knob, and the matcher binds `causal` from the graph.
_KMD_FIELDS = ["block_m", "causal", "ragged"]
_SHIPPING_KNOBS = ["block_m"]


def _attention_frame():
    return pd.DataFrame(
        {
            "kernel.block_m": [64, 128, 64, 128],
            "kernel.causal": [1, 1, 0, 0],
            "kernel.ragged": [0, 1, 0, 1],
            "gfx950_attention_dense.causal": [1, 1, 0, 0],
            "graph.flops": [1e12, 1e12, 2e12, 2e12],
            "device.cu_count": [256] * 4,
        }
    )


def test_generation_offers_kernel_features_only_for_the_shipping_knobs():
    """The runtime only admits `$kernel.*` features that are shipping-UED knobs; a
    graph-bound field is read through its problem-side twin instead."""
    frame = _attention_frame()
    signature, _ = feature_recipe(
        frame, set(frame.columns), None, _KMD_FIELDS, _SHIPPING_KNOBS, []
    )

    assert (
        "$kernel.block_m" in signature and "$gfx950_attention_dense.causal" in signature
    )
    assert not {"$kernel.causal", "$kernel.ragged"} & set(signature)
    assert [
        (entry["field"], entry["reason"], entry.get("read_instead"))
        for entry in withheld_kernel_fields(
            _KMD_FIELDS, _SHIPPING_KNOBS, set(frame.columns)
        )
    ] == [
        ("causal", "graph_bound", "gfx950_attention_dense.causal"),
        ("ragged", "not_a_shipping_knob", None),
    ]


def test_a_proposed_tensor_uid_reads_only_whether_the_tensor_is_bound(evaluator):
    """A matcher binds an optional tensor's uid (-1 when absent) so dispatch can find its
    buffer; a corpus fixes that uid, so a model reading the number learns the corpus's label
    for the tensor. The proposal reads it as a presence flag: two graphs that differ only in
    the uid they gave the bias get the same feature, and a graph without one does not.
    """
    from uhd_gen.features import evaluate_feature_maps

    frame = _attention_frame()
    frame["gfx950_attention_dense.bias.uid"] = [-1, 7, -1, 0]
    signature, omitted = feature_recipe(
        frame, set(frame.columns), None, _KMD_FIELDS, _SHIPPING_KNOBS, []
    )

    assert "$gfx950_attention_dense.bias.uid" not in signature
    flag = {"!=": ["$gfx950_attention_dense.bias.uid", -1]}
    assert flag in signature
    assert {
        "expression": "$gfx950_attention_dense.bias.uid",
        "reason": "tensor_identifier",
        "read_instead": flag,
    } in omitted
    rows = [{"gfx950_attention_dense.bias.uid": uid} for uid in (7, 3, 0, -1)]
    _, values = evaluate_feature_maps(rows, [flag], executable=evaluator)
    assert [row[0] for row in values] == [1.0, 1.0, 1.0, 0.0]


def _rule_frame():
    """One column per exclusion rule, and the columns the audit decided to keep."""
    return pd.DataFrame(
        {
            "graph.nodes[0].q.dims[0]": [2, 4, 8, 16],
            "graph.tensors[1].dims[0]": [2, 4, 8, 16],
            "graph.tensors[0].strides[2]": [8, 8, 8, 8],
            "graph.nodes[0].q.numel": [16, 32, 64, 128],
            "graph.nodes[0].attn_scale_value": [0.5, 0.25, 0.125, 0.0625],
            "flydsl_sdpa_rdna.scale": [1056964608, 1048576000, 1040187392, 1031798784],
            "gfx1151_wmma_attention.scale_bits": [7, 8, 9, 10],
            "flydsl_sdpa_rdna.scale_source": [0, 1, 0, 1],
            "device.total_global_mem": [2**36] * 4,
            "graph.nodes[0].q.strides[1]": [8, 8, 8, 8],
            "flydsl_sdpa_rdna.dropout_p": [0, 0, 1036831949, 1036831949],
            "graph.nodes[0].dropout_probability": [0.0, 0.0, 0.1, 0.1],
            "graph.nodes[0].q.virtual": [False, False, True, False],
            "graph.nodes[0].scale.dims[0]": [1, 1, 2, 2],
            "flydsl_sdpa_rdna.scale.uid": [-1, 11, -1, 11],
        }
    )


@pytest.mark.parametrize(
    ("column", "reason"),
    [
        ("graph.tensors[1].dims[0]", "positional_tensor"),
        ("graph.tensors[0].strides[2]", "positional_tensor"),
        ("graph.nodes[0].q.numel", "derived_numel"),
        ("graph.nodes[0].attn_scale_value", "caller_value"),
        ("flydsl_sdpa_rdna.scale", "caller_value"),
        ("gfx1151_wmma_attention.scale_bits", "caller_value"),
        ("device.total_global_mem", "board_identity"),
    ],
)
def test_a_proposal_leaves_out_each_excluded_column_and_records_why(column, reason):
    frame = _rule_frame()
    signature, omitted = feature_recipe(frame, set(frame.columns), None, None, [], [])
    assert "$" + column not in signature
    assert {"expression": "$" + column, "reason": reason} in omitted


def test_a_proposal_keeps_strides_dropout_virtual_and_the_columns_the_rules_resemble():
    """Strides, dropout and `virtual` are not excluded. The corpus varies strides (the
    `layout` facet) and dropout (the `form` facet), so each can say something about the
    problem, and the audit kept them. A scale tensor's uid is an identifier, read as
    presence, not a caller value, and a node's `scale` tensor dims are dims."""
    frame = _rule_frame()
    signature, omitted = feature_recipe(frame, set(frame.columns), None, None, [], [])
    for kept in (
        "graph.nodes[0].q.dims[0]",
        "graph.nodes[0].q.strides[1]",
        "flydsl_sdpa_rdna.dropout_p",
        "graph.nodes[0].dropout_probability",
        "graph.nodes[0].q.virtual",
        "graph.nodes[0].scale.dims[0]",
        "flydsl_sdpa_rdna.scale_source",
    ):
        assert "$" + kept in signature
        assert kept not in [e["expression"][1:] for e in omitted]
    assert {"!=": ["$flydsl_sdpa_rdna.scale.uid", -1]} in signature
    assert [
        entry["reason"]
        for entry in omitted
        if entry["expression"] == "$flydsl_sdpa_rdna.scale.uid"
    ] == ["tensor_identifier"]


@pytest.mark.parametrize(
    ("name", "caller_value"),
    [
        ("graph.nodes[0].attn_scale_value", True),
        ("graph.nodes[12].attn_scale_value", True),
        ("engine.scale", True),
        ("engine.scale_bits", True),
        ("engine.scale_value", True),
        ("engine.sm_scale", True),
        ("engine.sm_scale_bits", True),
        ("engine.sm_scale_value", True),
        ("engine.softmax_scale", True),
        ("engine.softmax_scale_bits", True),
        ("engine.softmax_scale_value", True),
        # A mode, a tensor of the scale, and tokens that only start or end like one.
        ("engine.scale_source", False),
        ("engine.scale.uid", False),
        ("engine.scale.dims[0]", False),
        ("engine.softmax_scale_x", False),
        ("engine.scale_bitsx", False),
        ("engine.x_scale", False),
        ("engine.rescale", False),
        ("graph.nodes[0].my_attn_scale_value", False),
        ("graph.nodes[0].attn_scale_value[0]", False),
        # `graph`, `device` and `kernel` are not a matcher's namespace.
        ("graph.scale", False),
        ("device.scale", False),
        ("kernel.scale", False),
    ],
)
def test_the_caller_value_rule_matches_whole_scale_tokens_of_a_matcher_namespace(
    name, caller_value
):
    from uhd_gen.proposal import is_caller_value

    assert is_caller_value(name) is caller_value


def test_a_search_names_a_flag_read_instead_only_when_its_recipe_reads_it():
    from uhd_gen.proposal import identifier_omissions, presence_flag, settle_omissions

    board = {"expression": "$device.total_global_mem", "reason": "board_identity"}
    omitted = [board, *identifier_omissions(["a.uid", "b.uid"], {"b.uid": -1})]
    recipe = ["$graph.flops", presence_flag("b.uid", -1)]
    assert settle_omissions(omitted, recipe) == [
        board,
        {"expression": "$a.uid", "reason": "tensor_identifier"},
        omitted[2],
    ]


def test_an_authored_recipe_is_never_filtered_by_the_exclusion_rules():
    frame = _rule_frame()
    authored = [
        "$graph.tensors[1].dims[0]",
        "$graph.nodes[0].attn_scale_value",
        "$device.total_global_mem",
    ]
    signature, omitted = feature_recipe(
        frame, set(frame.columns), authored, None, [], []
    )
    assert (signature, omitted) == (authored, [])


def _search_args(*args, **keywords):
    """`_l1_args` without its authored `--features`."""
    common = _l1_args(*args, **keywords)
    position = common.index("--features")
    return common[:position] + common[position + 2 :]


def _bench_publishing_excluded_columns(monkeypatch, provenance):
    """The L1 stand-in, publishing a positional copy, a scale value and a board field too."""
    import uhd_gen.generate

    requested = _immediate_bench(monkeypatch, provenance)
    bench = uhd_gen.generate._run_json

    def publishing(*arguments, **keywords):
        response = bench(*arguments, **keywords)
        size = response["features"]["graph.nodes[0].dy.dims[0]"]
        response["features"].update(
            {
                "graph.tensors[0].dims[0]": size,
                "graph.nodes[0].attn_scale_value": 1 / size,
                "device.total_global_mem": 2**36,
            }
        )
        return response

    monkeypatch.setattr("uhd_gen.generate._run_json", publishing)
    return requested


@pytest.mark.parametrize("authored", ["--features", "--feature-signature"])
def test_feature_search_with_an_authored_recipe_is_refused_naming_both(
    monkeypatch, tmp_path, evaluator, caplog, authored
):
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    requested = _bench_publishing_excluded_columns(
        monkeypatch, snapshot_provenance(tree)
    )
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(["$graph.flops"]), encoding="utf-8")
    command = _search_args(
        _graphs(tmp_path / "graphs"), tree, tmp_path / "out", evaluator
    )
    value = ["graph.flops"] if authored == "--features" else [str(recipe)]
    assert main([*command, authored, *value, "--feature-search"]) == 1
    assert "--feature-search" in caplog.text and authored in caplog.text
    # Refused before anything was measured.
    assert not requested


@pytest.mark.parametrize("authored", ["--features", "--feature-signature"])
def test_an_authored_recipe_skips_the_search_and_trains_as_written(
    monkeypatch, tmp_path, evaluator, authored
):
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _bench_publishing_excluded_columns(monkeypatch, snapshot_provenance(tree))

    def searched(*arguments, **keywords):
        raise AssertionError("an authored recipe must not be searched")

    monkeypatch.setattr("uhd_gen.feature_search.search_features", searched)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(["$graph.flops", "$graph.nodes[0].attn_scale_value"]),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    command = _search_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    value = (
        ["graph.flops", "graph.nodes[0].attn_scale_value"]
        if authored == "--features"
        else [str(recipe)]
    )
    assert main([*command, authored, *value]) == 0
    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    # Taken as written, the excluded column included.
    assert manifest["features_signature"] == [
        "$graph.flops",
        "$graph.nodes[0].attn_scale_value",
    ]
    assert manifest["feature_search"] is None
    assert not (output / "feature_search").exists()


def test_the_search_never_sees_the_evaluation_benchmarks(
    monkeypatch, tmp_path, evaluator
):
    import uhd_gen.feature_search as feature_search

    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _bench_publishing_excluded_columns(monkeypatch, snapshot_provenance(tree))
    held = [f"graph-{index}" for index in range(4)]
    listing = tmp_path / "eval.json"
    listing.write_text(json.dumps(held), encoding="utf-8")
    seen = []
    real = feature_search.search_features

    def spy(frame, **options):
        seen.append((frame, options["groups"]))
        return real(frame, **options)

    monkeypatch.setattr("uhd_gen.feature_search.search_features", spy)
    command = _search_args(
        _graphs(tmp_path / "graphs"),
        tree,
        tmp_path / "out",
        evaluator,
        "--eval-benchmarks",
        str(listing),
    )
    assert main([*command, "--feature-search"]) == 0
    [(frame, groups)] = seen
    trained = set(frame["benchmark"])
    assert trained and not trained & set(held)
    # Folds hold whole graphs: the group of a row is its benchmark.
    assert groups.tolist() == frame["benchmark"].astype(str).tolist()


def test_the_search_groups_a_graphs_rows_by_its_stripped_id(
    monkeypatch, tmp_path, evaluator
):
    """A graph id with surrounding whitespace is the same graph, as `evaluate` keys its
    problems: the search's folds read the stripped id."""
    import uhd_gen.generate

    real_recipe = uhd_gen.generate._search_recipe

    def padding(args, train_frame, *rest, **keywords):
        # Pad every other row's id (the corpus measures each graph once).
        ids = train_frame["benchmark"].astype(str)
        padded = ids.where(np.arange(len(ids)) % 2 == 0, ids + " ")
        return real_recipe(
            args, train_frame.assign(benchmark=padded), *rest, **keywords
        )

    monkeypatch.setattr("uhd_gen.generate._search_recipe", padding)
    frame, options, *_ = _spied_feature_search(monkeypatch, tmp_path, evaluator)
    assert frame["benchmark"].str.endswith(" ").any()
    assert options["groups"].tolist() == frame["benchmark"].str.strip().tolist()


def test_a_feature_search_with_a_patience_of_zero_runs_as_train_does(
    monkeypatch, tmp_path, evaluator
):
    """`generate --feature-search --early-stopping 0` measures and trains: the search reads
    a patience below 1 as `train` does, no early stop, rather than failing after the bench
    has run."""
    _, options, *_ = _spied_feature_search(
        monkeypatch, tmp_path, evaluator, "--early-stopping", "0"
    )
    assert options["early_stopping_rounds"] == 0


def _spied_feature_search(monkeypatch, tmp_path, evaluator, *extra, unbound=False):
    """`generate --feature-search` over a tree whose KDP kernels carry tile values, with a
    bench that also publishes two tensor uids (one optional) and an optional attribute
    (`unbound`: only on the graphs whose dim is even, as an SDPA binds its attn_mask).
    Returns what `search_features` was called with (its frame and keywords), the columns the
    bench published and the metric asked for.
    """
    import uhd_gen.feature_search as feature_search
    import uhd_gen.generate
    from uhd_gen.tests.kdp_stub import kdp

    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    (tree / "engine.kdp.json").write_text(
        json.dumps(kdp("33333333-3333-4333-8333-333333333330", UED, [64, 128, 64])),
        encoding="utf-8",
    )
    requested = _immediate_bench(monkeypatch, snapshot_provenance(tree))
    bench = uhd_gen.generate._run_json
    published = {
        "graph.nodes[0].dy.dims[0]",
        "device.cu_count",
        "graph.flops",
        "graph.nodes[0].in_1.uid",
        "graph.nodes[0].swish_beta",
        "engine7.bias.uid",
    }

    def publishing(*arguments, **keywords):
        response = bench(*arguments, **keywords)
        size = response["features"]["graph.nodes[0].dy.dims[0]"]
        response["features"].update(
            {
                # The matcher binds -1 to an absent optional tensor.
                "graph.nodes[0].in_1.uid": -1 if size % 2 else 5,
                "engine7.bias.uid": 3,
            }
        )
        if not (unbound and size % 2):
            response["features"]["graph.nodes[0].swish_beta"] = 1.0 + size / 10
        return response

    monkeypatch.setattr("uhd_gen.generate._run_json", publishing)
    seen = []
    real = feature_search.search_features

    def spy(frame, **options):
        seen.append((frame, options))
        return real(frame, **options)

    monkeypatch.setattr("uhd_gen.feature_search.search_features", spy)
    command = _search_args(
        _graphs(tmp_path / "graphs"), tree, tmp_path / "out", evaluator, *extra
    )
    assert main([*command, "--feature-search"]) == 0
    [(frame, options)] = seen
    assert published <= set(frame.columns)
    return frame, options, published, requested[0], tree


def test_feature_search_forwards_the_callers_options_to_the_search(
    monkeypatch, tmp_path, evaluator
):
    from uhd_gen.feature_search import catalog_values_from_tree
    from uhd_gen.optional import optional_features
    from uhd_gen.proposal import search_inputs

    frame, options, published, metric, tree = _spied_feature_search(
        monkeypatch,
        tmp_path,
        evaluator,
        "--adapter",
        "mlp_data",
        "--num-boost-round",
        "40",
        "--seed",
        "5",
        "--mlp-hidden",
        "8",
        "--mlp-epochs",
        "3",
        "--mlp-max-rows",
        "50",
        "--mlp-members",
        "2",
        "--mlp-seed",
        "4",
        "--max-candidates",
        "123",
        "--early-stopping",
        "9",
    )
    assert options["seed"] == 5
    assert options["adapter"] == "mlp_data"
    assert options["boost_rounds"] == 40
    assert options["early_stopping_rounds"] == 9
    assert options["max_candidates"] == 123
    # The gate fits the ensemble the model will be, --mlp-members included, and seeds each
    # fit itself, whatever --mlp-seed asks of the final model.
    assert options["mlp_options"] == {
        "hidden": (8,),
        "epochs": 3,
        "max_rows": 50,
        "members": 2,
    }
    # An engine estimate: scored by its error, never a regret within a problem.
    assert options["problems"] is None
    assert options["catalog_values"] == {"tile": [64, 128]}
    assert options["catalog_values"] == catalog_values_from_tree(tree, None)
    assert options["catalog_source"] == str(tree)
    # What the search may read is what the proposal rules leave: the identifiers only as
    # presence flags, the optional ones with the default an unbound row takes.
    columns, identifiers, guards, _ = search_inputs(
        frame, published, None, [], metric, evaluator
    )
    assert identifiers == ["engine7.bias.uid", "graph.nodes[0].in_1.uid"]
    assert guards == {"graph.nodes[0].in_1.uid": -1, "graph.nodes[0].swish_beta": 1.0}
    assert options["columns"] == columns
    assert options["presence_columns"] == identifiers
    assert options["guards"] == guards
    # The omissions it records are the proposal's.
    _, proposal_omitted = feature_recipe(
        frame, published, None, None, [], [], optional_features(evaluator)
    )
    assert options["omitted"] == proposal_omitted
    # The proposal is read as `train` reads it, for the run's metric.
    assert options["metric"] == metric
    # The search adds to the recipe generate proposes without it.
    proposal = [entry for entry in options["baseline"] if isinstance(entry, str)]
    assert "$graph.flops" in proposal and "$graph.nodes[0].dy.dims[0]" in proposal


def test_a_search_scores_a_proposed_optional_feature_some_graphs_leave_unbound(
    monkeypatch, tmp_path, evaluator
):
    """The proposal reads an optional attribute bare, and `train` reads it through
    value_or_default. The search scores the proposal the same way, so a corpus where some
    graphs leave the attribute unbound is searched and trained rather than refused by the
    evaluator; the recipe keeps the proposal's entry as written."""
    frame, options, _, metric, _ = _spied_feature_search(
        monkeypatch, tmp_path, evaluator, unbound=True
    )
    assert frame["graph.nodes[0].swish_beta"].isna().any()
    assert frame["graph.nodes[0].swish_beta"].notna().any()
    assert "$graph.nodes[0].swish_beta" in options["baseline"]
    assert options["metric"] == metric
    manifest = json.loads(
        (tmp_path / "out" / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert "$graph.nodes[0].swish_beta" in manifest["features_signature"]


def test_feature_search_without_options_searches_for_the_tree_with_the_runs_seed(
    monkeypatch, tmp_path, evaluator
):
    from uhd_gen.feature_search import MAX_CANDIDATES

    _, options, _, _, _ = _spied_feature_search(monkeypatch, tmp_path, evaluator)
    assert options["seed"] == 0
    assert options["adapter"] == "tree_data"
    assert options["max_candidates"] == MAX_CANDIDATES
    assert options["mlp_options"] == {}
    assert options["catalog_values"] == {"tile": [64, 128]}


@pytest.mark.parametrize(
    ("metric", "target", "objective"),
    [("tflops", "tflops", "max"), ("time", "avgTimeMs", "min")],
)
def test_feature_search_scores_the_label_of_the_metric_it_was_asked_for(
    monkeypatch, tmp_path, evaluator, metric, target, objective
):
    _, options, _, requested, _ = _spied_feature_search(
        monkeypatch, tmp_path, evaluator, "--metric", metric
    )
    assert requested == metric
    assert (options["target"], options["objective"]) == (target, objective)


def test_a_search_names_the_flag_read_instead_only_for_a_flag_the_recipe_reads(
    monkeypatch, tmp_path, evaluator
):
    _spied_feature_search(monkeypatch, tmp_path, evaluator)
    output = tmp_path / "out"
    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    recipe = manifest["features_signature"]
    entries = {
        entry["expression"]: entry
        for entry in manifest["omitted_proposals"]
        if entry["reason"] == "tensor_identifier"
    }
    assert set(entries) == {"$engine7.bias.uid", "$graph.nodes[0].in_1.uid"}
    # The search keeps every flag the proposal reads, so each identifier names the flag
    # read instead, and only a flag the recipe reads is named.
    for entry in entries.values():
        flag = entry.get("read_instead")
        assert flag is not None and flag in recipe
    # The report beside the model says the same.
    report = json.loads(
        (output / "feature_search" / "feature_search_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["exclusions"] == manifest["omitted_proposals"]


def test_the_default_proposal_records_its_exclusions_in_the_manifest(
    monkeypatch, tmp_path, evaluator
):
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _bench_publishing_excluded_columns(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    command = _search_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    assert main(command) == 0
    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert {
        (entry["expression"], entry["reason"])
        for entry in manifest["omitted_proposals"]
    } == {
        ("$graph.tensors[0].dims[0]", "positional_tensor"),
        ("$graph.nodes[0].attn_scale_value", "caller_value"),
        ("$device.total_global_mem", "board_identity"),
    }
    assert manifest["feature_search"] is None
    assert "graph.tensors" not in json.dumps(manifest["features_signature"])


def test_a_search_is_not_started_for_a_promotion_arch_the_corpus_lacks(
    monkeypatch, tmp_path, evaluator, caplog
):
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _bench_publishing_excluded_columns(monkeypatch, snapshot_provenance(tree))
    searched = []
    monkeypatch.setattr(
        "uhd_gen.feature_search.search_features",
        lambda *arguments, **options: searched.append(options),
    )
    command = _search_args(
        _graphs(tmp_path / "graphs"),
        tree,
        tmp_path / "out",
        evaluator,
        "--arch",
        "gfx999",
        "--feature-search",
    )
    assert main(command) == 1
    assert "absent from the observed device architectures" in caplog.text
    assert not searched


def test_a_search_reads_only_the_kernel_fields_a_model_may_rank_on(evaluator):
    from uhd_gen.proposal import search_inputs

    frame = pd.DataFrame(
        {
            "graph.nodes[0].q.dims[0]": [64, 128, 256],
            "kernel.block_m": [64, 128, 64],
            "kernel.ragged": [0, 1, 0],
        }
    )
    published = set(frame.columns)
    # A catalog run offers a shipping knob (block_m), not every KMD field (ragged).
    columns, *_ = search_inputs(
        frame, published, _KMD_FIELDS, _SHIPPING_KNOBS, "tflops", evaluator
    )
    assert columns == ["graph.nodes[0].q.dims[0]", "kernel.block_m"]
    # An engine-level run offers none.
    columns, *_ = search_inputs(frame, published, None, [], "tflops", evaluator)
    assert columns == ["graph.nodes[0].q.dims[0]"]


def test_feature_search_trains_on_its_recipe_and_records_the_report(
    monkeypatch, tmp_path, evaluator
):
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _bench_publishing_excluded_columns(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    command = _search_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    assert main([*command, "--feature-search"]) == 0

    manifest = json.loads(
        (output / "generation_manifest.json").read_text(encoding="utf-8")
    )
    searched = manifest["feature_search"]
    assert Path(searched["report"]) == (
        output.resolve() / "feature_search" / "feature_search_report.json"
    )
    recipe = json.loads(
        (output / "feature_search" / "recipe.json").read_text(encoding="utf-8")
    )
    assert manifest["features_signature"] == recipe
    assert searched["features"] == len(recipe)
    # The search adds to the proposal, and says whether the gate let it.
    assert searched["schema"] == "uhd_gen.feature_search/2"
    assert (searched["chosen"] == "searched") == bool(searched["added"])
    assert searched["decision"]
    assert len(recipe) == searched["baseline_features"] + len(searched["added"])
    # The model trained on the searched recipe, and nothing a rule excludes entered it.
    assert json.loads((output / "features.json").read_text(encoding="utf-8")) == recipe
    assert not {
        "$graph.tensors[0].dims[0]",
        "$graph.nodes[0].attn_scale_value",
        "$device.total_global_mem",
    } & set(json.dumps(recipe).replace('"', " ").split())
    reasons = {
        entry["expression"]: entry["reason"] for entry in manifest["omitted_proposals"]
    }
    assert reasons["$graph.tensors[0].dims[0]"] == "positional_tensor"
    assert reasons["$graph.nodes[0].attn_scale_value"] == "caller_value"
    assert reasons["$device.total_global_mem"] == "board_identity"


def _catalog_train_frame(graphs=40):
    """A catalog's training rows: each graph (an extent M) on one board, timed with four
    `block_m` configurations. M is padded to the block, so the fill orders a problem's rows.
    An optional attribute is unbound on every third graph."""
    rows = []
    for graph in range(graphs):
        extent = 40 + 37 * graph
        for tile in (16, 32, 64, 128):
            padded = -(-extent // tile) * tile
            rows.append(
                {
                    "benchmark": f"graph-{graph}",
                    "device": "board",
                    "graph.nodes[0].x.dims[0]": extent,
                    "graph.nodes[0].swish_beta": (
                        None if graph % 3 == 0 else 1.0 + graph / 10
                    ),
                    "device.cu_count": 120,
                    "kernel.block_m": tile,
                    "tflops": extent / (padded * (1 + tile / 256)),
                }
            )
    return pd.DataFrame(rows)


def _catalog_recipe(monkeypatch, tmp_path, evaluator, *extra):
    """generate's recipe for a catalog ranker (`_recipe`, as `run_generate` calls it) with
    `--feature-search`: the training rows, what `search_features` was called with, and the
    recipe, omissions and search the run would record."""
    import uhd_gen.feature_search as feature_search
    from uhd_gen.evaluate import resolve_grouping
    from uhd_gen.generate import _recipe

    frame = _catalog_train_frame()
    published = set(frame.columns) - {"benchmark", "device", "tflops"}
    args = _generate_arguments(
        "--role",
        "sort_kernel_catalog",
        "--feature-search",
        "--num-boost-round",
        "20",
        "--feature-evaluator",
        evaluator,
        *extra,
    )
    seen = []
    real = feature_search.search_features

    def spy(train, **options):
        seen.append(options)
        return real(train, **options)

    monkeypatch.setattr("uhd_gen.feature_search.search_features", spy)
    signature, omitted, _, search = _recipe(
        args,
        frame,
        published,
        ["block_m"],
        ["block_m"],
        False,
        ("tflops", "tflops"),
        resolve_grouping(frame),
        _ued_tree(tmp_path / "descriptors"),
        tmp_path / "stage",
    )
    [options] = seen
    return frame, options, signature, omitted, search


def test_a_catalog_ranker_search_is_scored_by_the_regret_within_each_problem(
    monkeypatch, tmp_path, evaluator
):
    from uhd_gen.evaluate import problem_keys, resolve_grouping

    frame, options, _, _, search = _catalog_recipe(monkeypatch, tmp_path, evaluator)
    # A problem is a graph on a device, as `evaluate` groups one.
    assert (
        options["problems"].tolist()
        == problem_keys(frame, resolve_grouping(frame)).tolist()
    )
    assert search["summary"]["loss"] == "regret"
    # The proposal reads the optional attribute bare, as `train` is handed it; the search
    # scores it through its default on the graphs that leave it unbound.
    assert "$graph.nodes[0].swish_beta" in options["baseline"]
    assert frame["graph.nodes[0].swish_beta"].isna().any()


def test_dim_tiles_join_the_proposal_the_search_adds_to_and_their_omissions_are_kept(
    monkeypatch, tmp_path, evaluator
):
    _, options, signature, omitted, _ = _catalog_recipe(
        monkeypatch,
        tmp_path,
        evaluator,
        "--dim-tile",
        "graph.nodes[0].x.dims[0]=kernel.block_m",
    )
    grid = {"ceil_div": ["$graph.nodes[0].x.dims[0]", "$kernel.block_m"]}
    remainder = {"%": ["$graph.nodes[0].x.dims[0]", "$kernel.block_m"]}
    assert grid in options["baseline"] and remainder in options["baseline"]
    assert signature[: len(options["baseline"])] == options["baseline"]
    # One board: the grid per CU would read a device field that never varies, so the
    # proposal omits it, and the searched run records that as the proposal does.
    assert {
        "expression": {"/": [grid, "$device.cu_count"]},
        "constant_device_fields": ["device.cu_count"],
    } in omitted


def test_a_searched_run_records_the_proposals_omissions_not_the_searchs(
    monkeypatch, tmp_path, evaluator
):
    """The search reads no column the proposal does not and keeps every proposal entry, so
    an exclusion only the search makes (an optional column holding strings, which the
    proposal reads as written) would name a column the recipe reads: the run records the
    proposal's omissions, and the search's own exclusions stay out of the manifest."""
    import uhd_gen.generate
    from uhd_gen.optional import optional_features

    real = uhd_gen.generate.search_inputs
    excluded = {
        "expression": "$graph.nodes[0].swish_beta",
        "reason": "optional_categorical",
    }

    def search_inputs(*arguments):
        columns, identifiers, guards, omitted = real(*arguments)
        return columns, identifiers, guards, [*omitted, excluded]

    monkeypatch.setattr(uhd_gen.generate, "search_inputs", search_inputs)
    frame, options, signature, omitted, _ = _catalog_recipe(
        monkeypatch, tmp_path, evaluator
    )
    assert "$graph.nodes[0].swish_beta" in signature
    assert excluded not in options["omitted"] and excluded not in omitted
    _, proposal_omitted = feature_recipe(
        frame,
        set(frame.columns) - {"benchmark", "device", "tflops"},
        None,
        ["block_m"],
        ["block_m"],
        [],
        optional_features(evaluator),
    )
    assert omitted == proposal_omitted


def _passing_gate(monkeypatch):
    """Script the search's scores so the gate passes: cross-validation prefers every prefix,
    and on the gate the candidate's per-graph loss is the baseline's less 0.1."""
    import uhd_gen.feature_search as feature_search

    widths = []
    noise = np.linspace(-0.01, 0.01, 50)

    def cross_validate(trainer, loss, matrix, label, fold_of):
        widths.append(matrix.shape[1])
        return np.full(50, 0.5) - 0.1 * (matrix.shape[1] > widths[0])

    def predict(self, adapter, matrix, label, groups, train, test, seed=None):
        return np.full(len(test), float(matrix.shape[1]))

    def per_graph(self, rows, predicted):
        base = np.full(50, 0.5)
        return base if int(predicted[0]) == widths[0] else base - 0.1 + noise

    monkeypatch.setattr(feature_search, "_cross_validate", cross_validate)
    monkeypatch.setattr(feature_search._Trainer, "predict", predict)
    monkeypatch.setattr(feature_search._Loss, "per_graph", per_graph)


def test_a_search_that_passes_its_gate_is_the_recipe_the_run_trains(
    monkeypatch, tmp_path, evaluator
):
    _passing_gate(monkeypatch)
    _, options, signature, omitted, search = _catalog_recipe(
        monkeypatch, tmp_path, evaluator
    )
    summary = search["summary"]
    assert summary["chosen"] == "searched" and summary["added"], summary["decision"]
    assert signature == search["recipe"]
    assert signature[: len(options["baseline"])] == options["baseline"]
    assert len(signature) == len(options["baseline"]) + len(summary["added"])
    assert omitted == search["omitted"]


@pytest.mark.parametrize(
    "authored",
    [
        ["$kernel.causal", "$graph.flops"],
        [{"ceil_div": ["$graph.flops", "$kernel.ragged[0]"]}],
    ],
)
def test_an_authored_recipe_reading_an_unexposed_kernel_field_is_refused_before_training(
    authored,
):
    frame = _attention_frame()
    with pytest.raises(ValueError, match="does not expose as knobs"):
        feature_recipe(
            frame, set(frame.columns), authored, _KMD_FIELDS, _SHIPPING_KNOBS, []
        )


def test_an_authored_recipe_reading_kernel_priority_is_admitted():
    """`$kernel.priority` is the kernel's declared priority, which the runtime binds for
    every candidate; it is neither a KMD field nor a knob, so containment does not apply.
    An indexed read is an ordinary field read and stays contained."""
    frame = _attention_frame()
    authored = [{"/": ["$kernel.priority", "$graph.flops"]}, "$kernel.block_m"]
    signature, _ = feature_recipe(
        frame, set(frame.columns), authored, _KMD_FIELDS, _SHIPPING_KNOBS, []
    )
    assert signature == authored
    with pytest.raises(ValueError, match=r"reads \[priority\]"):
        feature_recipe(
            frame,
            set(frame.columns),
            ["$kernel.priority[0]"],
            _KMD_FIELDS,
            _SHIPPING_KNOBS,
            [],
        )


def test_the_bench_is_run_for_real_and_a_failing_exit_is_refused(tmp_path, monkeypatch):
    """Every other test replaces `_run_json`; this one runs a stand-in executable, so the
    exit status and the one-JSON-object rule are what is checked. The child gets this
    process's environment, as `bench_environment` gives it: an interpreter that finds its
    libpython through LD_LIBRARY_PATH cannot start without it."""
    import os
    import sys

    from uhd_gen.generate import _run_json

    monkeypatch.delenv("HIPDNN_CACHE_DIR", raising=False)
    environment = dict(os.environ)

    def bench(body: str) -> list:
        script = tmp_path / f"bench{len(list(tmp_path.glob('bench*')))}.py"
        script.write_text(body, encoding="utf-8")
        return [sys.executable, str(script)]

    commands: list = []
    answered = _run_json(
        bench("print('{\"avg_time_ms\": 1.5}')"),
        environment,
        tmp_path / "logs",
        0,
        commands,
    )
    assert answered == {"avg_time_ms": 1.5} and commands[0]["returncode"] == 0

    with pytest.raises(ValueError, match=r"hipdnn_bench failed \(3\)"):
        _run_json(
            bench("import sys\nprint('{}')\nsys.exit(3)"),
            environment,
            tmp_path / "logs",
            1,
            commands,
        )
    with pytest.raises(ValueError, match="one JSON response"):
        _run_json(
            bench("print('not json')"), environment, tmp_path / "logs", 2, commands
        )


def test_a_bench_that_outlasts_its_timeout_is_killed_and_refused(tmp_path, monkeypatch):
    import os
    import sys

    from uhd_gen.generate import _run_json

    monkeypatch.delenv("HIPDNN_CACHE_DIR", raising=False)

    script = tmp_path / "hang.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    commands: list = []
    with pytest.raises(ValueError, match="timed out after 0.5 s"):
        _run_json(
            [sys.executable, str(script)],
            dict(os.environ),
            tmp_path / "logs",
            0,
            commands,
            timeout=0.5,
        )
    assert commands[0]["returncode"] is None
    assert (tmp_path / "logs" / "000000.stderr.txt").is_file()


def test_a_timed_out_graph_is_a_failed_graph_not_a_hang(monkeypatch, tmp_path, caplog):
    """The budget reaches every bench run, and a run past it fails its graph like any other
    failing run: the generate run reports the failure instead of waiting on the bench.
    """
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    seen = []

    def bench(command, environment, log_dir, ordinal, commands, timeout=None):
        seen.append(timeout)
        raise ValueError(f"hipdnn_bench timed out after {timeout:g} s")

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    find_any_bench(monkeypatch)
    arguments = [
        "generate",
        "--graphs",
        str(_graphs(tmp_path / "graphs", 1)),
        "--descriptor-tree",
        str(tree),
        "--engine-id",
        "7",
        "--role",
        "predict_engine",
        "--arch",
        "gfx942",
        "--bench-timeout",
        "12.5",
        "--output-dir",
        str(tmp_path / "out"),
    ]
    assert main(arguments) == 1
    assert seen and set(seen) == {12.5}
    assert "timed out after 12.5 s" in caplog.text


def test_each_bench_run_starts_from_an_empty_cache_of_its_own(tmp_path):
    """A run may leave a winner record; the next run, of the same graph or another, must not
    find it."""
    import os
    import sys

    from uhd_gen.generate import _run_json

    script = tmp_path / "bench.py"
    script.write_text(
        "import os, pathlib\n"
        "cache = pathlib.Path(os.environ['HIPDNN_CACHE_DIR'])\n"
        "assert not any(cache.iterdir()), 'cache not empty'\n"
        "(cache / 'winner').write_text('x')\n"
        "print('{}')\n",
        encoding="utf-8",
    )
    root = tmp_path / "cache"
    commands: list = []
    for ordinal in range(2):
        _run_json(
            [sys.executable, str(script)],
            {**os.environ, "HIPDNN_CACHE_DIR": str(root)},
            tmp_path / "logs",
            ordinal,
            commands,
        )
    assert not any(root.iterdir())


def test_the_bench_sweep_entry_is_read_as_the_bench_writes_it(monkeypatch, tmp_path):
    """The staged entry is what TestCandidatePageJson pins hipdnn_bench to emit; each value
    must reach its own column, so a renamed key fails here or there."""
    sample = (
        Path(__file__).resolve().parents[1]
        / "dataset"
        / "tests"
        / "fixtures"
        / "hipdnn_bench_sweep_result.json"
    )
    entry = json.loads(sample.read_text(encoding="utf-8"))
    row = _collect(monkeypatch, tmp_path, [_sweep(_page(), entry)])[0][0]
    assert (
        row["minTimeMs"],
        row["avgTimeMs"],
        row["robustMeanMs"],
        row["stddevMs"],
        row["iters"],
    ) == (2.0, 2.75, 2.5, 0.125, 40)
    assert row["is_valid"] is True and row["numerically_valid"] is True
    assert row["validation"] == entry["validation"]


def _generate_arguments(*extra):
    import argparse

    # add_generate_arguments imports uhd_gen's command line, and with it the training stack.
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.generate import add_generate_arguments

    parser = argparse.ArgumentParser()
    add_generate_arguments(parser)
    return parser.parse_args(
        [
            "--graphs",
            "g",
            "--descriptor-tree",
            "t",
            "--engine-id",
            "7",
            "--output-dir",
            "o",
            *extra,
        ]
    )


def test_generate_hands_train_every_mlp_option_it_was_given_and_only_those():
    """`generate` trains through `train`, so an option it parsed but did not forward would
    silently fit the defaults."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import adapter_args

    given = _generate_arguments(
        "--adapter",
        "mlp_data",
        "--mlp-hidden",
        "16,8",
        "--mlp-members",
        "2",
        "--mlp-epochs",
        "5",
        "--mlp-seed",
        "9",
        "--mlp-max-rows",
        "100",
    )
    assert adapter_args(given) == [
        "--adapter",
        "mlp_data",
        "--mlp-hidden",
        "16,8",
        "--mlp-members",
        "2",
        "--mlp-epochs",
        "5",
        "--mlp-seed",
        "9",
        "--mlp-max-rows",
        "100",
    ]
    assert adapter_args(_generate_arguments("--adapter", "mlp_data")) == [
        "--adapter",
        "mlp_data",
    ]
    assert adapter_args(_generate_arguments("--mlp-epochs", "5")) == [
        "--adapter",
        "tree_data",
        "--mlp-epochs",
        "5",
    ]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--mlp-epochs", "5"], "--mlp-epochs apply only to --adapter mlp_data"),
        (
            ["--adapter", "linear_data", "--mlp-seed", "1", "--mlp-members", "2"],
            "--mlp-members, --mlp-seed apply only to --adapter mlp_data",
        ),
        (
            ["--adapter", "mlp_data", "--group-by-feature", "kernel.tile"],
            "tree_data option",
        ),
    ],
)
def test_generate_refuses_an_adapter_option_that_does_not_apply_before_measuring(
    extra, message
):
    """Checked on the arguments alone: no corpus is read and no GPU is touched."""
    from uhd_gen.generate import _check_generate_arguments

    with pytest.raises(ValueError, match=message):
        _check_generate_arguments(
            _generate_arguments(*extra), False, Path("nonexistent-output"), Path("t")
        )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--feature-search", "--adapter", "linear_data"],
            "--feature-search scores its candidates for a tree_data or mlp_data model, "
            "not --adapter linear_data",
        ),
        (
            ["--feature-search", "--metric", "tflops", "time"],
            "scored for one metric's label.*pass one --metric",
        ),
        (["--dim-tile", "no_separator"], "--dim-tile requires DIMENSION=KERNEL_FIELD"),
    ],
)
def test_generate_refuses_a_search_it_cannot_score_and_a_malformed_dim_tile_before_measuring(
    extra, message
):
    from uhd_gen.generate import _check_generate_arguments

    with pytest.raises(ValueError, match=message):
        _check_generate_arguments(
            _generate_arguments(*extra), False, Path("nonexistent-output"), Path("t")
        )


@pytest.mark.parametrize("adapter", ["tree_data", "mlp_data"])
def test_generate_accepts_a_search_with_dim_tiles_for_each_adapter_and_a_repeated_metric(
    adapter,
):
    from uhd_gen.generate import _check_generate_arguments

    _check_generate_arguments(
        _generate_arguments(
            "--feature-search",
            "--dim-tile",
            "dim=tile",
            "--adapter",
            adapter,
            "--metric",
            "time",
            "time",
            "--metric",
            "time",
        ),
        False,
        Path("nonexistent-output"),
        Path("t"),
    )


def test_both_entry_points_take_the_search_options_with_the_same_spellings():
    import argparse

    from uhd_gen.feature_search import SEARCH_ADAPTERS, add_feature_search_arguments

    standalone = argparse.ArgumentParser()
    add_feature_search_arguments(standalone)
    for adapter in SEARCH_ADAPTERS:
        given = [
            "--adapter",
            adapter,
            "--seed",
            "3",
            "--max-candidates",
            "9",
            "--num-boost-round",
            "40",
            "--early-stopping",
            "7",
        ]
        searching = standalone.parse_args(["--input", "x", "--output-dir", "o", *given])
        generating = _generate_arguments("--feature-search", *given)
        options = (
            "adapter",
            "seed",
            "max_candidates",
            "num_boost_round",
            "early_stopping",
        )
        assert [getattr(searching, name) for name in options] == [adapter, 3, 9, 40, 7]
        assert [getattr(generating, name) for name in options] == [adapter, 3, 9, 40, 7]
    # Left out, both take the same defaults.
    searching = standalone.parse_args(["--input", "x", "--output-dir", "o"])
    generating = _generate_arguments("--feature-search")
    for name in ("num_boost_round", "early_stopping"):
        assert getattr(searching, name) == getattr(generating, name)


def test_generate_trains_the_adapter_it_was_asked_for_on_the_metric_it_was_asked_for(
    monkeypatch, tmp_path, evaluator
):
    """`generate` trains through `train`: an mlp_data run must come out as an mlp_data model
    that names the requested metric, not a tree_data one."""
    main = _cli()
    tree = _ued_tree(tmp_path / "descriptors")
    _immediate_bench(monkeypatch, snapshot_provenance(tree))
    output = tmp_path / "out"
    common = _l1_args(_graphs(tmp_path / "graphs"), tree, output, evaluator)
    assert (
        main(
            [
                *common,
                "--adapter",
                "mlp_data",
                "--metric",
                "time",
                "--mlp-epochs",
                "5",
                "--mlp-members",
                "1",
            ]
        )
        == 0
    )
    uhd = json.loads(
        (output / "model" / "heuristic.uhd.json").read_text(encoding="utf-8")
    )
    assert uhd["adapter"] == "mlp_data" and "tree_data" not in uhd
    assert (uhd["score"]["metric"], uhd["objective"]) == ("time", "min")


MLP_REFUSALS = [
    (
        ["--dataset", "ds", "--slot", "dkdv"],
        "a slot has no time of its own.*metric-less.*names the metric.*tree_data or "
        "linear_data",
    ),
    (["--role", "sort_kernel_catalog"], "pass --metric tflops or --metric time"),
    (
        ["--role", "sort_kernel_catalog", "--dataset", "ds"],
        "pass --metric tflops or --metric time",
    ),
]


@pytest.mark.parametrize(("extra", "message"), MLP_REFUSALS)
def test_an_mlp_data_run_that_cannot_train_is_refused_before_anything_is_measured(
    monkeypatch, tmp_path, caplog, extra, message
):
    """A slot ranker must be metric-less and an mlp_data model names a metric; a catalog
    run with no --metric could fall back to the metric-less robustMeanMs label only after the
    sweep. Both are decided on the arguments, before the bench or a dataset is touched.
    """
    main = _cli()
    touched = []
    for name in ("_measure", "load_dataset"):
        monkeypatch.setattr(
            f"uhd_gen.generate.{name}",
            lambda *args, name=name, **kwargs: touched.append(name),
        )
    arguments = [
        "generate",
        "--adapter",
        "mlp_data",
        "--descriptor-tree",
        str(tmp_path / "tree"),
        "--output-dir",
        str(tmp_path / "out"),
        *(["--graphs", str(tmp_path)] if "--dataset" not in extra else []),
        *extra,
    ]
    assert main(arguments) == 1
    assert not touched
    assert re.search(message, caplog.text)
    assert not (tmp_path / "out").exists()
