# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""L1 labels describe an engine's immediate execution, not a tuned configuration."""
import copy
import json
import logging
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from uhd_gen.dataset.training_table import best_per_shape
from uhd_gen.features import compute_features_hash
from uhd_gen.immediate import (
    ROLE,
    check_model_binding,
    evaluate_immediate,
    feature_semantics_note,
    normalize_corpus,
    normalize_row,
    prediction_scorer,
    recorded_feature_semantics,
    training_binding,
    validate_binding,
    validate_model,
    validate_signature,
)
from uhd_gen.promote import _apply, build_plan


UHD = "727e5401-3b99-49ff-a2fc-68fd4eedbb54"
UED = "6d2b90f4-8c15-4a37-9e58-04b7c3fa1d62"
KMD = "3f8a1c07-52d9-4e61-b0a4-9c7d61e2830f"


PROVENANCE = {
    "ued": {"id": UED, "revision": "1.0"},
    "kmd": {"id": KMD, "revision": "1.0"},
    "umd": [],
}


def measurement(*, engine=7, graph="graph", elapsed=2.0, robust=2.5, metric="tflops"):
    name = f"provider:engine{engine}"
    selector = "provider-1/immediate-2/library-3"
    # As GenericEngine emits it: the selector revision beside the descriptor provenance.
    return {
        "engine_id": engine,
        "engine_name": name,
        "graph_id": graph,
        "graph_key": graph,
        "device_id": "board",
        "arch": "gfx942",
        "binding": {
            "engine": name,
            "role": ROLE,
            "arch": "gfx942",
            "metric": metric,
            "selector_revision": selector,
            "trained_against": {
                **copy.deepcopy(PROVENANCE),
                "selector_revision": selector,
            },
        },
        "features": {"graph.flops": 2e12, "graph.nodes": 1, "device.cu_count": 120},
        # The label is `avgTimeMs` (RFC 0019.13 §11.2). `robustMeanMs` differs on
        # purpose, so reading the wrong column yields a wrong TFLOPS.
        "avgTimeMs": elapsed,
        "robustMeanMs": robust,
        "stddevMs": 0.05,
        "iters": 30,
        "is_valid": True,
        "selection_mode": "immediate",
        "timing_statistic": "robustMeanMs",
    }


# Callers need the `evaluator` fixture: features_hash comes from the shared runtime
# binary (RFC 0019 §6.3).
def descriptor(row, metric="tflops", signature=("$graph.flops",)):
    return {
        "version": "1.0",
        "id": UHD,
        "name": "immediate model",
        "adapter": "tree_data",
        "trained_against": row["binding"]["trained_against"],
        "objective": {"tflops": "max", "time": "min"}[metric],
        "score": {"metric": metric, "calibrated": True, "transform": "log1p"},
        "features_signature": list(signature),
        "features_hash": compute_features_hash(list(signature)),
        "tree_data": {"artifact": "model.bin"},
    }


def bundle(
    row, prediction, training_keys=(), metric="tflops", signature=("$graph.flops",)
):
    # The owning engine is in the manifest binding, not the descriptor (RFC 0019 §3.1).
    scorer = (
        prediction
        if callable(prediction)
        else lambda frame: np.full(len(frame), prediction)
    )
    return SimpleNamespace(
        descriptor=descriptor(row, metric, signature),
        manifest={
            "training_problem_keys": list(training_keys),
            "binding": copy.deepcopy(row["binding"]),
            "arch": row["arch"],
        },
        scorer=scorer,
    )


def test_import_derives_physical_throughput_from_full_graph_and_mean_timing():
    """A calibrated score trains on `avgTimeMs` (RFC 0019.13 §11.2, §10.6.2)."""
    row = normalize_row(measurement())
    # 2e12 flops / (2.0 ms * 1e9). Off robustMeanMs=2.5 this would read 800.
    assert row["tflops"] == 1000.0
    assert row["timing_statistic"] == "avgTimeMs"
    assert row["robustMeanMs"] == 2.5, "§8.5's statistic stays, informationally"
    assert (row["stddevMs"], row["iters"]) == (0.05, 30), "§8.3's noise columns survive"
    assert normalize_row(row)["tflops"] == row["tflops"]


def test_a_label_keeps_what_it_was_timed_under_through_every_normalization():
    """The bench's timing quality and floor total, and the --bench-* columns a collection
    wrote, survive normalizing a response and normalizing the stored row again, which is
    how training reads a corpus; a response without them adds none."""
    response = {
        **measurement(),
        "timing_quality": "unstalled",
        "timed_total_ms": 5.25,
        "benchMinTimedMs": 5.0,
        "benchWarmup": 20,
    }
    recorded = {
        "timingQuality": "unstalled",
        "timedTotalMs": 5.25,
        "benchMinTimedMs": 5.0,
        "benchWarmup": 20,
    }
    row = normalize_row(response)
    assert {key: row[key] for key in recorded} == recorded
    assert {key: normalize_row(row)[key] for key in recorded} == recorded
    assert not set(normalize_row(measurement())) & set(recorded)


def test_a_raw_bench_response_keeps_the_options_it_reports_it_ran_under():
    """A `--collect-immediate` response names its floor and the floor's cap, warmup,
    stability and iteration ceiling; normalizing it records them as the bench* columns a
    collection writes, the stability as the request gave it rather than the float the bench
    printed. A column a collection recorded wins, and a reported default adds no column.
    """
    response = {
        **measurement(),
        "min_timed_ms": 5.0,
        "max_timed_iterations": 50,
        "timed_total_ms": 5.02,
        "warmup_iterations": 20,
        "stability_threshold": 0.019999999552965164,
        "max_iterations": 50,
    }
    columns = (
        "benchMinTimedMs",
        "benchWarmup",
        "benchStability",
        "benchMaxIterations",
        "benchMaxTimedIterations",
    )
    row = normalize_row(response)
    assert {key: row.get(key) for key in columns} == {
        "benchMinTimedMs": 5.0,
        "benchWarmup": 20,
        "benchStability": 0.02,
        "benchMaxIterations": 50,
        "benchMaxTimedIterations": 50,
    }
    assert "benchMaxTimedIterations" not in normalize_row(
        {**response, "max_timed_iterations": 10000}
    )
    assert (
        normalize_row({**response, "benchMaxIterations": 60})["benchMaxIterations"]
        == 60
    )
    defaults = {
        **measurement(),
        "warmup_iterations": 10,
        "stability_threshold": 0.05000000074505806,
        "max_iterations": 100,
    }
    assert not set(normalize_row(defaults)) & set(columns)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("timing_quality", "stalled"),
        ("timed_total_ms", -1.0),
        ("timed_total_ms", float("inf")),
        ("benchMinTimedMs", "5"),
        # A count the bench could only have run whole.
        ("benchWarmup", 2.5),
        ("benchMaxIterations", 99.9),
        ("max_iterations", 99.9),
    ],
)
def test_a_timing_record_the_bench_could_not_have_written_is_refused(field, bad):
    with pytest.raises(ValueError):
        normalize_row({**measurement(), field: bad})


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timing_cannot_become_a_training_label(bad):
    row = measurement(elapsed=bad)
    with pytest.raises(ValueError, match="avgTimeMs must be a positive finite number"):
        normalize_row(row)


def test_unknown_work_count_and_supplied_rate_are_not_substitutes_for_flops():
    row = measurement()
    row["tflops"] = 999.0
    with pytest.raises(ValueError, match="supplied tflops differs"):
        normalize_row(row)
    row["features"].pop("graph.flops")
    with pytest.raises(
        ValueError, match="graph.flops must be a positive finite number"
    ):
        normalize_row(row)


@pytest.mark.parametrize(
    "where", ["envelope", "feature", "expression", "sweep", "label"]
)
def test_candidate_information_cannot_enter_an_l1_corpus_or_recipe(where):
    row = measurement()
    if where == "expression":
        with pytest.raises(
            ValueError,
            match=r"cannot depend on kernel/candidate/timing inputs: \$kernel.tile_m",
        ):
            validate_signature([{"/": ["$graph.flops", "$kernel.tile_m"]}])
    elif where == "label":
        # The label is envelope, never a feature input: reading it would fit the answer.
        with pytest.raises(
            ValueError,
            match=r"cannot depend on kernel/candidate/timing inputs: \$graph.avgTimeMs",
        ):
            validate_signature(["$graph.avgTimeMs"])
    elif where == "sweep":
        with pytest.raises(
            ValueError, match="one row per engine/graph/device, not a candidate sweep"
        ):
            normalize_corpus(pd.DataFrame([row, copy.deepcopy(row)]))
    else:
        if where == "envelope":
            row["candidate_id"] = "winner"
        else:
            row["features"]["kernel.tile_m"] = 64
        with pytest.raises(
            ValueError,
            match=(
                r"candidate/search data: \['candidate_id'\]"
                if where == "envelope"
                else r"cannot depend on kernel/candidate/timing inputs: \$kernel.tile_m"
            ),
        ):
            normalize_row(row)


def test_engine_selector_provenance_is_the_descriptor_set_and_cannot_drift_mid_corpus():
    row = measurement()
    row["binding"]["trained_against"] = {
        "engine": {"name": row["engine_name"], "version": "v1"}
    }
    with pytest.raises(
        ValueError, match=r"trained_against has unknown members: \['engine'\]"
    ):
        normalize_row(row)

    first, second = measurement(), measurement(graph="other")
    second["binding"]["selector_revision"] = "provider-1/immediate-9/library-3"
    with pytest.raises(
        ValueError, match="provenance changed within the immediate corpus"
    ):
        normalize_corpus(pd.DataFrame([first, second]))

    third = measurement(graph="third")
    third["binding"]["trained_against"]["ued"]["revision"] = "2.0"
    with pytest.raises(
        ValueError, match="provenance changed within the immediate corpus"
    ):
        normalize_corpus(pd.DataFrame([first, third]))


def _built_by(codegen, **arguments):
    """A measurement whose engine reports `codegen` as its code objects' revision."""
    row = measurement(**arguments)
    if codegen is not None:
        row["binding"]["trained_against"]["codegen_revision"] = codegen
    return row


def _rebuilt(row, drift):
    """`row` measured again after a rebuild: by another compiler, by a build at another
    feature semantics revision, or with another selector."""
    row = copy.deepcopy(row)
    if drift == "codegen":
        row["binding"]["trained_against"]["codegen_revision"] = "cg-B"
    elif drift == "semantics":
        # Recorded beside the binding, never a compatibility key (RFC 0019 §6.9).
        row["binding"]["feature_semantics_revision"] = 2
    else:
        selector = "provider-1/immediate-9/library-3"
        row["binding"]["selector_revision"] = selector
        row["binding"]["trained_against"]["selector_revision"] = selector
    return row


def _scored_by_the_runtime(measured, runtime):
    response = copy.deepcopy(runtime)
    response.update(model=UHD, status="available", metric="tflops", value=1234)
    scorer = prediction_scorer(descriptor(measured), [response])
    assert scorer(normalize_corpus(pd.DataFrame([measured]))).tolist() == [1234]


#: Each compares a first measurement (or the model trained on it) with a second one.
_BINDING_SITES = {
    "normalize_corpus": lambda first, second: normalize_corpus(
        pd.DataFrame([first, dict(second, graph_id="other", graph_key="other")])
    ),
    "best_per_shape": lambda first, second: best_per_shape(
        [("a", normalize_row(first)), ("b", normalize_row(second))]
    ),
    "prediction_scorer": _scored_by_the_runtime,
    "check_model_binding": lambda first, second: check_model_binding(
        descriptor(first), normalize_corpus(pd.DataFrame([second]))
    ),
}


@pytest.mark.parametrize("drift", ["codegen", "semantics", "selector"])
@pytest.mark.parametrize("site", sorted(_BINDING_SITES))
def test_code_objects_from_another_compiler_are_the_same_binding(
    evaluator, caplog, site, drift
):
    """`trained_against.codegen_revision` names the code objects, which the runtime binds
    a model across with a warning, and the binding's `feature_semantics_revision` is only
    recorded; the selector revision stays the contract."""
    first = _built_by("cg-A")
    second = _rebuilt(first, drift)
    if drift == "selector":
        with pytest.raises(
            ValueError, match="selector|provenance changed|two engine bindings"
        ):
            _BINDING_SITES[site](first, second)
        return
    _BINDING_SITES[site](first, second)
    # A model checked against an engine built by another compiler is warned about.
    if site in ("prediction_scorer", "check_model_binding"):
        assert ("codegen_revision" in caplog.text) == (drift == "codegen")


@pytest.mark.parametrize(
    "revisions, recorded",
    [(("cg-A", "cg-A"), "cg-A"), (("cg-A", "cg-B"), None), (("cg-A", None), None)],
    ids=["shared", "two_compilers", "one_unrecorded"],
)
def test_training_records_the_codegen_revision_every_row_shares(
    caplog, revisions, recorded
):
    rows = [
        _built_by(codegen, graph=f"g{index}") for index, codegen in enumerate(revisions)
    ]
    _, binding, warning = training_binding(normalize_corpus(pd.DataFrame(rows)))
    assert binding["trained_against"].get("codegen_revision") == recorded
    assert (
        binding["trained_against"]["selector_revision"]
        == rows[0]["binding"]["selector_revision"]
    )
    assert (warning is not None and "code generations" in warning) == (recorded is None)


def test_every_runtime_response_is_checked_against_the_model(evaluator):
    """Each response's provenance is compared, not only the first one's."""
    row = measurement()
    first = copy.deepcopy(row)
    first.update(model=UHD, status="available", metric="tflops", value=1234)
    second = _rebuilt(dict(first, graph_id="other", graph_key="other"), "selector")
    with pytest.raises(ValueError, match="selector_revision"):
        prediction_scorer(descriptor(row), [first, second])


def test_responses_from_one_rebuilt_engine_warn_once(evaluator, caplog):
    """Every response from an engine another compiler rebuilt reports the same provenance;
    the codegen difference is warned about once, not once per response."""
    model = _built_by("cg-A")
    responses = []
    for index in range(3):
        response = _rebuilt(
            dict(model, graph_id=f"g{index}", graph_key=f"g{index}"), "codegen"
        )
        response.update(model=UHD, status="available", metric="tflops", value=1234)
        responses.append(response)
    prediction_scorer(descriptor(model), responses)
    warnings = [
        record
        for record in caplog.records
        if record.levelname == "WARNING" and "model records" in record.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "snapshot, snapshot_codegen",
    [
        ("provenance", None),
        ("provenance", "cg-A"),
        ("provenance", "cg-B"),
        ("descriptor_tree", None),
    ],
    ids=["unrecorded", "agreeing", "disagreeing", "descriptor_tree"],
)
def test_an_l1_records_the_codegen_revision_of_its_rows_not_of_its_snapshot(
    tmp_path, evaluator, caplog, snapshot, snapshot_codegen
):
    """A provenance snapshot names the contract the rows were measured under; the
    code objects they were measured on are the rows' to say. A snapshot that records
    other code objects is warned about."""
    pytest.importorskip("lightgbm")
    from uhd_gen.__main__ import main

    root = tmp_path / "descriptors"
    root.mkdir()
    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}")
        row["features"]["graph.flops"] = float(2e9 * (index + 1))
        # Bound by the descriptor set, which a descriptor tree also names.
        row["binding"]["trained_against"] = {**PROVENANCE, "codegen_revision": "cg-A"}
        rows.append(row)
    corpus = tmp_path / "immediate.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    if snapshot == "provenance":
        recorded = tmp_path / "provenance.json"
        recorded.write_text(
            json.dumps(
                {
                    **PROVENANCE,
                    **(
                        {"codegen_revision": snapshot_codegen}
                        if snapshot_codegen
                        else {}
                    ),
                }
            ),
            encoding="utf-8",
        )
        source = ["--provenance", str(recorded)]
    else:
        (root / "engine.ued.json").write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "id": UED,
                    "name": rows[0]["engine_name"],
                    "metadata": KMD,
                }
            ),
            encoding="utf-8",
        )
        (root / "metadata.kmd.json").write_text(
            json.dumps({"version": "1.0", "id": KMD}), encoding="utf-8"
        )
        source = ["--descriptor-tree", str(root), "--engine", rows[0]["engine_name"]]
    model_dir = tmp_path / "trained"
    assert (
        main(
            [
                "train",
                "--role",
                ROLE,
                "--input",
                str(corpus),
                *source,
                "--features",
                "graph.flops",
                "--num-boost-round",
                "4",
                "--early-stopping",
                "2",
                "--output-dir",
                str(model_dir),
            ]
        )
        == 0
    )
    (model,) = model_dir.glob("*.uhd.json")
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["codegen_revision"] == "cg-A"
    assert {key: trained[key] for key in PROVENANCE} == PROVENANCE
    warned = [
        r.getMessage()
        for r in caplog.records
        if "codegen_revision" in r.getMessage() or "code generations" in r.getMessage()
    ]
    assert len(warned) == (snapshot_codegen == "cg-B"), warned


def test_cross_engine_labels_require_the_same_full_graph_work_count():
    first, second = measurement(), measurement(engine=8)
    second["features"]["graph.flops"] *= 2
    with pytest.raises(ValueError, match="logical work count cannot change"):
        normalize_corpus(pd.DataFrame([first, second]))


def test_a_failed_correctness_verdict_survives_import_without_its_label():
    """RFC 0019 §13.2: the row keeps its verdict and reason but not its timing."""
    wrong = measurement()
    wrong.update(numerically_valid=False, validation="output_mismatch: wrong output")
    row = normalize_row(wrong)
    assert row["numerically_valid"] is False
    assert row["validation"] == "output_mismatch: wrong output"
    for label in ("avgTimeMs", "robustMeanMs", "stddevMs", "tflops"):
        assert row[label] is None, label
    # The verdict and the missing label survive a corpus round trip.
    [again] = normalize_corpus(pd.DataFrame([row])).to_dict(orient="records")
    assert (again["numerically_valid"], again["validation"]) == (
        False,
        row["validation"],
    )
    assert pd.isna(again["avgTimeMs"])

    # An undecided verdict stays None and keeps its measurement.
    unknown = measurement(graph="other")
    unknown.update(numerically_valid=None, validation="no_reference: one engine ran")
    row = normalize_row(unknown)
    assert row["numerically_valid"] is None and row["validation"].startswith("no_ref")
    assert row["avgTimeMs"] == 2.0


def test_a_pick_checked_wrong_is_not_the_oracle_of_selection_regret(evaluator):
    """The fastest engine was wrong, so it is dropped from the rows and the oracle."""
    wrong, valid = measurement(elapsed=1), measurement(engine=8, elapsed=4)
    wrong.update(numerically_valid=False, validation="output_mismatch: wrong output")
    report = evaluate_immediate(
        pd.DataFrame([wrong, valid]),
        [bundle(wrong, 2000), bundle(valid, 500)],
        eval_fraction=1,
        seed=0,
        include_per_problem=True,
    )
    assert report["metrics"]["prediction_coverage"]["rows"] == 1
    [problem] = report["per_problem"]
    assert (problem["engines"], problem["picked_engine"]) == (1, 8)
    assert report["metrics"]["immediate_selection"]["problems_compared"] == 0


@pytest.mark.parametrize("transform", [None, ""])
def test_an_omitted_transform_is_the_runtimes_identity(evaluator, transform):
    """The runtime treats an empty or omitted transform as identity."""
    model = descriptor(measurement())
    if transform is None:
        del model["score"]["transform"]
    else:
        model["score"]["transform"] = transform
    assert validate_model(model).name == "tflops"
    model["score"]["transform"] = "sqrt"
    with pytest.raises(ValueError, match="transform"):
        validate_model(model)


def test_single_engine_predictions_have_signed_errors_without_fake_ranking_regret(
    evaluator,
):
    row = measurement()
    report = evaluate_immediate(
        pd.DataFrame([row]), [bundle(row, 1200)], eval_fraction=1, seed=0
    )
    calibration = report["metrics"]["calibration"]
    assert calibration["signed_bias_tflops"] == 200
    assert calibration["signed_relative_bias"] == pytest.approx(0.2)
    assert report["metrics"]["immediate_selection"]["problems_compared"] == 0
    assert report["metrics"]["immediate_selection"]["regret"]["mean"] is None


def test_selection_regret_compares_other_immediate_engines_not_tuned_candidates(
    evaluator,
):
    fast, slow = measurement(), measurement(engine=8, elapsed=4)
    report = evaluate_immediate(
        pd.DataFrame([fast, slow]),
        [bundle(fast, 400), bundle(slow, 600)],
        eval_fraction=1,
        seed=0,
        include_per_problem=True,
    )
    assert report["metrics"]["immediate_selection"]["regret"]["mean"] == pytest.approx(
        0.5
    )
    assert report["per_problem"][0]["picked_engine"] == 8
    assert (
        report["metrics"]["per_engine"][fast["engine_name"]]["signed_bias_tflops"]
        == -600
    )


def test_holdout_is_checked_by_graph_device_keys_not_input_filename(evaluator):
    row = measurement()
    report = evaluate_immediate(
        pd.DataFrame([row]),
        [bundle(row, 1000, [("graph", "board")])],
        eval_fraction=1,
        seed=0,
    )
    assert report["holdout_integrity"]["status"] == "COMPROMISED"


def test_runtime_prediction_must_match_measured_request_but_can_use_new_l1_model(
    evaluator,
):
    row = measurement()
    row["binding"]["uhd_id"] = "old-model"
    response = copy.deepcopy(row)
    response.update(model=UHD, status="available", metric="tflops", value=1234)
    response["binding"]["uhd_id"] = UHD
    model = descriptor(row)
    scorer = prediction_scorer(model, [response])
    assert scorer(normalize_corpus(pd.DataFrame([row]))).tolist() == [1234]
    changed = copy.deepcopy(row)
    changed["features"]["constraint.workspace_limit"] = 0
    with pytest.raises(
        ValueError, match="differs from the measured graph/device/constraints"
    ):
        scorer(normalize_corpus(pd.DataFrame([changed])))
    # An answer in another metric is refused, never converted.
    wrong_metric = copy.deepcopy(response)
    wrong_metric["metric"] = "time"
    with pytest.raises(ValueError, match="metric"):
        prediction_scorer(model, [wrong_metric])


def test_a_runtime_prediction_from_another_provider_build_scores_the_measurement(
    evaluator,
):
    """`binding.provider_build` is a diagnostic: a rebuilt provider answers the same request."""
    row = measurement()
    build = {"name": "provider", "version": "1.0+aaaaaaa", "api_version": "1"}
    row["binding"]["provider_build"] = build
    response = copy.deepcopy(row)
    response.update(model=UHD, status="available", metric="tflops", value=1234)
    response["binding"]["provider_build"] = {**build, "version": "1.0+bbbbbbb"}
    scorer = prediction_scorer(descriptor(row), [response])
    assert scorer(normalize_corpus(pd.DataFrame([row]))).tolist() == [1234]
    response["binding"]["selector_revision"] = "another-selector"
    with pytest.raises(ValueError, match="differs from the measured"):
        prediction_scorer(descriptor(row), [response])(
            normalize_corpus(pd.DataFrame([row]))
        )


def test_time_predictions_rank_lower_first_and_report_in_milliseconds(evaluator):
    """RFC 0019 §4.4: `time` is avgTimeMs directly and lower wins."""
    fast, slow = measurement(metric="time"), measurement(
        engine=8, elapsed=4, metric="time"
    )
    report = evaluate_immediate(
        pd.DataFrame([fast, slow]),
        [bundle(fast, 3.0, metric="time"), bundle(slow, 2.5, metric="time")],
        eval_fraction=1,
        seed=0,
        include_per_problem=True,
    )
    assert (report["metric"], report["target"], report["objective"]) == (
        "time",
        "avgTimeMs",
        "min",
    )
    assert report["per_problem"][0]["picked_engine"] == 8
    assert report["per_problem"][0]["best_immediate_time"] == 2.0
    assert report["metrics"]["immediate_selection"]["regret"]["mean"] == pytest.approx(
        1.0
    )
    assert report["metrics"]["per_engine"][fast["engine_name"]][
        "signed_bias_time"
    ] == pytest.approx(1.0)


def test_engines_are_only_compared_in_one_metric(evaluator):
    first, second = measurement(), measurement(engine=8)
    with pytest.raises(ValueError, match="same metric"):
        evaluate_immediate(
            pd.DataFrame([first, second]),
            [bundle(first, 1000), bundle(second, 2.0, metric="time")],
            eval_fraction=1,
            seed=0,
        )


def test_real_immediate_training_and_promotion_loads_standard_calibrated_artifact(
    tmp_path, evaluator
):
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main
    from uhd_gen.evaluate import load_model
    from uhd_gen.immediate import read_corpus

    root = tmp_path / "descriptors"
    root.mkdir()
    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}")
        row["features"]["graph.flops"] = float(2e9 * (index + 1))
        row["avgTimeMs"] = (index + 1) / (1 + index / 240)
        rows.append(row)
    (root / "engine.ued.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "id": UED,
                "name": rows[0]["engine_name"],
                "metadata": KMD,
            }
        ),
        encoding="utf-8",
    )
    (root / "metadata.kmd.json").write_text(
        json.dumps({"version": "1.0", "id": KMD}), encoding="utf-8"
    )
    corpus = tmp_path / "immediate.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    model_dir = tmp_path / "trained"
    assert (
        main(
            [
                "train",
                "--role",
                ROLE,
                "--input",
                str(corpus),
                "--features",
                "graph.flops",
                "--num-boost-round",
                "4",
                "--early-stopping",
                "2",
                "--output-dir",
                str(model_dir),
            ]
        )
        == 0
    )
    plan = build_plan(model_dir, root, role=ROLE, arch="gfx942")
    _apply(plan)
    installed = load_model(plan.destination_descriptor.parent)
    predictions = installed.scorer(read_corpus(corpus))
    assert installed.role == ROLE
    assert np.all(
        np.abs(predictions - np.asarray([2 * (1 + index / 240) for index in range(24)]))
        < 0.3
    )
    ued = json.loads((root / "engine.ued.json").read_text(encoding="utf-8"))
    assert ued[ROLE]["gfx942"] == [installed.descriptor["id"]]


def test_time_l1_training_declares_the_metric_its_label_and_direction(
    tmp_path, evaluator
):
    """A label or objective contradicting the metric is refused before any output."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}", metric="time")
        row["features"]["graph.flops"] = float(2e9 * (index + 1))
        row["avgTimeMs"] = 1.0 + index / 10
        rows.append(row)
    corpus = tmp_path / "immediate.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    model_dir = tmp_path / "trained"
    common = [
        "train",
        "--role",
        ROLE,
        "--input",
        str(corpus),
        "--features",
        "graph.flops",
        "--num-boost-round",
        "4",
        "--early-stopping",
        "2",
    ]
    assert (
        main(
            [
                *common,
                "--metric",
                "time",
                "--target",
                "tflops",
                "--output-dir",
                str(model_dir),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                *common,
                "--metric",
                "time",
                "--objective",
                "max",
                "--output-dir",
                str(model_dir),
            ]
        )
        == 1
    )
    assert not model_dir.exists()
    assert main([*common, "--metric", "time", "--output-dir", str(model_dir)]) == 0
    uhd = json.loads((model_dir / "heuristic.uhd.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (model_dir / "train_manifest.json").read_text(encoding="utf-8")
    )
    assert uhd["objective"] == "min"
    assert uhd["score"] == {"metric": "time", "calibrated": True, "transform": "log"}
    assert (
        manifest["target"],
        manifest["score_metric"],
        manifest["timing_statistic"],
    ) == ("avgTimeMs", "time", "avgTimeMs")


def test_rows_record_their_feature_semantics_revision_and_never_refuse_on_it(
    tmp_path, evaluator, caplog
):
    """A binding records the revision its features were computed at; train keeps rows of
    any revision, counts them in its manifest, warns about rows of another revision and
    only notes rows that record none."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main
    from uhd_gen.features import evaluator_feature_semantics_revision

    caplog.set_level(logging.INFO)
    current = evaluator_feature_semantics_revision(evaluator)
    other = current + 1
    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}")
        row["features"]["graph.flops"] = float(2e9 * (index + 1))
        row["avgTimeMs"] = 1.0 + index / 10
        # A third each: this build's revision, another one, and an older build's none.
        revision = (current, other, None)[index % 3]
        if revision is not None:
            row["binding"]["feature_semantics_revision"] = revision
        rows.append(row)
    corpus = tmp_path / "immediate.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    model_dir = tmp_path / "trained"
    code = main(
        [
            "train",
            "--role",
            ROLE,
            "--input",
            str(corpus),
            "--features",
            "graph.flops",
            "--num-boost-round",
            "4",
            "--early-stopping",
            "2",
            "--output-dir",
            str(model_dir),
        ]
    )
    assert code == 0
    manifest = json.loads(
        (model_dir / "train_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["rows_feature_semantics_revisions"] == {
        str(current): 8,
        str(other): 8,
        "unrecorded": 8,
    }
    uhd = json.loads((model_dir / "heuristic.uhd.json").read_text(encoding="utf-8"))
    assert uhd["trained_against"]["feature_semantics_revision"] == current
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(f"8 at revision {other} of 24 row(s)" in text for text in warnings)
    # Rows that record no revision are of unknown revision: noted, never warned about.
    assert not any("unrecorded" in text for text in warnings)
    assert "8 of 24 row(s) record no feature semantics revision" in caplog.text


def test_catalog_rows_record_the_revision_their_page_reported():
    """A catalog sweep row carries no binding; its candidate page's revision is a column."""
    frame = pd.DataFrame(
        [
            {"benchmark": "g0", "feature_semantics_revision": 2},
            {"benchmark": "g1", "feature_semantics_revision": 2},
            {"benchmark": "g2", "feature_semantics_revision": None},
            {"benchmark": "g3", "feature_semantics_revision": 1},
        ]
    )
    counts = recorded_feature_semantics(frame)
    assert counts == {"1": 1, "2": 2, "unrecorded": 1}
    assert feature_semantics_note(counts, 2, "rows") == (
        "rows: 1 at revision 1 of 4 row(s) were collected at another feature semantics "
        "revision than 2; features those revisions changed may differ"
    )
    # Rows that carry neither a binding nor the column record nothing.
    assert recorded_feature_semantics(pd.DataFrame([{"benchmark": "g0"}])) == {
        "unrecorded": 1
    }
    assert feature_semantics_note({"unrecorded": 3}, 2, "rows") is None
    # An empty binding cell (a CSV corpus) and 0 (the schema's "not reported") record none.
    assert recorded_feature_semantics(
        pd.DataFrame(
            [
                {"benchmark": "g0", "binding": "", "feature_semantics_revision": None},
                {"benchmark": "g1", "binding": None, "feature_semantics_revision": 0},
            ]
        )
    ) == {"unrecorded": 2}


@pytest.mark.parametrize("revision", [0, "2", True, 1.5])
def test_a_binding_revision_must_be_a_whole_number(revision):
    binding = {**measurement()["binding"], "feature_semantics_revision": revision}
    with pytest.raises(ValueError, match="feature_semantics_revision"):
        validate_binding(binding)


def test_a_prediction_the_runtime_would_refuse_is_a_decline_not_a_broken_artifact(
    evaluator,
):
    """log1p-space predictions below zero invert into (-1, 0): a per-row decline."""
    good, bad = measurement(), measurement(engine=8, graph="other")
    report = evaluate_immediate(
        pd.DataFrame([good, bad]),
        [bundle(good, 1200), bundle(bad, -5)],
        eval_fraction=1,
        seed=0,
    )
    assert report["metrics"]["unscored_rows"]["total"] == 1
    assert report["metrics"]["unscored_rows"]["per_engine"][bad["engine_name"]] == 1
    assert report["metrics"]["calibration"]["rows"] == 1
    assert report["metrics"]["calibration"]["signed_bias_tflops"] == 200


def test_a_model_that_can_score_nothing_is_still_a_failure(evaluator):
    """A model declining every row would leave the engine on static ordering."""
    row = measurement()
    with pytest.raises(ValueError, match="scored no evaluation row"):
        evaluate_immediate(
            pd.DataFrame([row]), [bundle(row, -1)], eval_fraction=1, seed=0
        )


def test_rows_collected_for_one_metric_cannot_score_a_model_of_another(evaluator):
    """Rows described under one metric's selector cannot evaluate another's model."""
    row = measurement()
    with pytest.raises(
        ValueError, match="collected for metric 'tflops'.*predicts 'time'"
    ):
        evaluate_immediate(
            pd.DataFrame([row]),
            [bundle(row, 2.0, metric="time")],
            eval_fraction=1,
            seed=0,
        )
    # The model's selector revision must match the rows' too.
    model = bundle(row, 1000)
    model.descriptor["trained_against"] = {
        **PROVENANCE,
        "selector_revision": "provider-1/immediate-9/library-3",
    }
    with pytest.raises(ValueError, match="selector revision"):
        evaluate_immediate(pd.DataFrame([row]), [model], eval_fraction=1, seed=0)


def test_a_measurement_must_name_the_metric_it_was_described_under():
    row = measurement()
    row["binding"].pop("metric")
    with pytest.raises(ValueError, match="binding.metric"):
        normalize_row(row)
    # The bench's requested metric must agree with the binding.
    row = measurement()
    row["metric"] = "time"
    with pytest.raises(ValueError, match="collected for metric 'tflops'"):
        normalize_row(row)


def test_a_time_label_needs_no_flop_count_but_a_throughput_label_does():
    """A provider with no FLOP count (conv backward) still yields `time` labels."""
    counted, uncounted = measurement(metric="time"), measurement(
        graph="bwd", metric="time"
    )
    uncounted["features"].pop("graph.flops")
    frame = normalize_corpus(pd.DataFrame([counted, uncounted]))
    assert frame.set_index("benchmark").loc["bwd", "avgTimeMs"] == 2.0
    assert pd.isna(frame.set_index("benchmark").loc["bwd", "tflops"])
    throughput = measurement(graph="bwd")
    throughput["features"].pop("graph.flops")
    with pytest.raises(ValueError, match="graph.flops"):
        normalize_row(throughput)


DY = "graph.nodes[0].dy.dims[0]"


def test_a_mixed_operation_corpus_scores_with_a_signature_that_defaults_absent_inputs(
    evaluator,
):
    """`value_or_default` covers a `dy` a row lacks; a bare reference is refused."""
    forward, backward = measurement(), measurement(graph="bwd")
    backward["features"][DY] = 4
    frame = pd.DataFrame([forward, backward])
    defaulted = [{"value_or_default": [f"${DY}", 0]}]
    report = evaluate_immediate(
        frame, [bundle(forward, 1000, signature=defaulted)], eval_fraction=1, seed=0
    )
    assert report["metrics"]["calibration"]["rows"] == 2
    with pytest.raises(ValueError, match="does not evaluate"):
        evaluate_immediate(
            frame,
            [bundle(forward, 1000, signature=[f"${DY}"])],
            eval_fraction=1,
            seed=0,
        )


def test_a_declined_fastest_engine_is_still_the_oracle_and_its_loss_is_reported(
    evaluator,
):
    """A declined engine still sets the oracle, so the pick's loss shows as regret."""
    fast, slow = measurement(elapsed=2.0), measurement(engine=8, elapsed=4.0)
    report = evaluate_immediate(
        pd.DataFrame([fast, slow]),
        [bundle(fast, -1), bundle(slow, 500)],
        eval_fraction=1,
        seed=0,
        include_per_problem=True,
    )
    problem = report["per_problem"][0]
    assert (problem["picked_engine"], problem["picked_by"]) == (8, "prediction")
    assert problem["best_immediate_tflops"] == 1000
    assert problem["immediate_selection_regret"] == pytest.approx(0.5)
    assert report["metrics"]["immediate_selection"]["regret"]["mean"] == pytest.approx(
        0.5
    )
    coverage = report["metrics"]["prediction_coverage"]
    assert (
        coverage["rows"],
        coverage["scored_rows"],
        coverage["problems_fully_scored"],
    ) == (2, 1, 0)
    assert (
        report["metrics"]["calibration"]["rows"] == 1
    ), "accuracy is over scored rows only"


def test_a_problem_no_engine_scores_is_picked_by_the_static_rules(evaluator):
    """`sortEngineIds` puts deterministic MIOpen last despite its negative ID."""
    deterministic = (
        -6748551569128940061
    )  # engineNameToId("MIOPEN_ENGINE_DETERMINISTIC")
    rows = [
        measurement(engine=engine, graph=graph)
        for graph in ("graph", "declined")
        for engine in (7, deterministic)
    ]
    frame = pd.DataFrame(rows)

    def declines_one_graph(prediction):
        return lambda frame: np.where(
            frame["benchmark"].eq("declined"), -1.0, prediction
        )

    report = evaluate_immediate(
        frame,
        [
            bundle(rows[0], declines_one_graph(1000)),
            bundle(rows[1], declines_one_graph(900)),
        ],
        eval_fraction=1,
        seed=0,
        include_per_problem=True,
    )
    picked = {
        tuple(item["key"]): (item["picked_engine"], item["picked_by"])
        for item in report["per_problem"]
    }
    assert picked[("declined", "board")] == (7, "static_order")
    assert picked[("graph", "board")] == (7, "prediction")


def test_a_declined_runtime_prediction_is_unscored_not_an_error(evaluator):
    """An INVALID or UNAVAILABLE answer is a decline, ordered statically."""
    row = measurement()
    response = copy.deepcopy(row)
    response.update(model=UHD, status="INVALID", metric="tflops", value=0)
    scorer = prediction_scorer(descriptor(row), [response])
    assert np.isnan(scorer(normalize_corpus(pd.DataFrame([row])))).all()
    response["status"] = "SOMETHING"
    with pytest.raises(ValueError, match="unknown status"):
        prediction_scorer(descriptor(row), [response])


def test_a_mixed_forward_backward_corpus_trains_and_evaluates_end_to_end(
    tmp_path, evaluator
):
    """Forward rows publish `x` and a FLOP count; backward rows only `dy`."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}", metric="time")
        if index % 2:
            row["features"].pop("graph.flops")
            row["features"][DY] = index + 1
        else:
            row["features"]["graph.nodes[0].x.dims[0]"] = index + 1
        row["avgTimeMs"] = 1.0 + index / 10
        rows.append(row)
    corpus, recipe = tmp_path / "mixed.json", tmp_path / "features.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    recipe.write_text(
        json.dumps(
            [
                {"value_or_default": [f"${DY}", 0]},
                {"value_or_default": ["$graph.nodes[0].x.dims[0]", 0]},
            ]
        ),
        encoding="utf-8",
    )
    model_dir, report = tmp_path / "model", tmp_path / "report.json"
    assert (
        main(
            [
                "train",
                "--role",
                ROLE,
                "--input",
                str(corpus),
                "--feature-signature",
                str(recipe),
                "--metric",
                "time",
                "--feature-evaluator",
                evaluator,
                "--num-boost-round",
                "4",
                "--early-stopping",
                "2",
                "--output-dir",
                str(model_dir),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "evaluate",
                "--input",
                str(corpus),
                "--model-dir",
                str(model_dir),
                "--eval-fraction",
                "1",
                "--feature-evaluator",
                evaluator,
                "--output",
                str(report),
            ]
        )
        == 0
    )
    scored = json.loads(report.read_text(encoding="utf-8"))["metrics"][
        "prediction_coverage"
    ]
    assert scored["scored_rows"] == scored["rows"] == 24


def test_a_normalized_corpus_written_as_csv_normalizes_again(tmp_path):
    """Read back exactly: 404843781.80777544 is one of the values pandas' default CSV parser
    reads an ulp away, which then contradicts the row's own feature map."""
    from uhd_gen.corpus_io import read_corpus_frame

    row = measurement()
    row["features"]["device.peak_memory_bandwidth"] = 404843781.80777544
    normalized = normalize_corpus(pd.DataFrame([row]))
    path = tmp_path / "corpus.csv"
    normalized.to_csv(path, index=False)

    again = normalize_corpus(read_corpus_frame(path))
    assert again["device.peak_memory_bandwidth"].tolist() == [404843781.80777544]


def test_the_emitted_training_slice_is_every_problem_the_report_held_out_and_no_other(
    tmp_path, evaluator
):
    """`--emit-train-slice` writes the rows of the problems the report did not score, so
    training on it can never see an evaluated problem."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    rows = []
    for index in range(24):
        row = measurement(graph=f"graph-{index}", metric="time")
        row["features"]["graph.flops"] = 1e9 * (index + 1)
        row["avgTimeMs"] = 1.0 + index / 10
        rows.append(row)
    corpus, recipe = tmp_path / "corpus.json", tmp_path / "features.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    recipe.write_text(json.dumps(["$graph.flops"]), encoding="utf-8")
    model_dir, report = tmp_path / "model", tmp_path / "report.json"
    common = ["--feature-evaluator", evaluator]
    assert (
        main(
            [
                "train",
                "--role",
                ROLE,
                "--input",
                str(corpus),
                "--feature-signature",
                str(recipe),
                "--metric",
                "time",
                "--num-boost-round",
                "4",
                "--early-stopping",
                "2",
                "--output-dir",
                str(model_dir),
                *common,
            ]
        )
        == 0
    )
    train_slice = tmp_path / "slice" / "train.csv"
    assert (
        main(
            [
                "evaluate",
                "--input",
                str(corpus),
                "--model-dir",
                str(model_dir),
                "--eval-fraction",
                "0.25",
                "--emit-train-slice",
                str(train_slice),
                "--output",
                str(report),
                *common,
            ]
        )
        == 0
    )
    split = json.loads(report.read_text(encoding="utf-8"))["split"]
    assert split["train_slice"] == str(train_slice)
    held_out = {key[0] for key in split["eval_problem_keys"]}
    # The slice is the normalized corpus: a problem's graph is its `benchmark`.
    sliced = pd.read_csv(train_slice, dtype={"benchmark": str})
    kept = set(sliced["benchmark"])
    assert held_out and kept
    assert kept.isdisjoint(held_out)
    assert kept | held_out == {f"graph-{index}" for index in range(24)}
    assert len(sliced) == len(kept)


def test_import_immediate_joins_responses_into_one_normalized_corpus(tmp_path, caplog):
    """`uhd-gen import-immediate` reads bench responses and writes the corpus training reads,
    as JSON or CSV by suffix; any other suffix is refused."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(
        json.dumps([measurement(graph="g0"), measurement(graph="g1")]), encoding="utf-8"
    )
    second.write_text(json.dumps([measurement(graph="g2")]), encoding="utf-8")

    as_json, as_csv = tmp_path / "out" / "corpus.json", tmp_path / "out" / "corpus.csv"
    assert (
        main(
            [
                "import-immediate",
                "--input",
                str(first),
                str(second),
                "--output",
                str(as_json),
            ]
        )
        == 0
    )
    rows = json.loads(as_json.read_text(encoding="utf-8"))
    assert sorted(row["benchmark"] for row in rows) == ["g0", "g1", "g2"]
    assert all(row["avgTimeMs"] > 0 for row in rows)

    assert (
        main(["import-immediate", "--input", str(first), "--output", str(as_csv)]) == 0
    )
    assert sorted(pd.read_csv(as_csv, dtype={"benchmark": str})["benchmark"]) == [
        "g0",
        "g1",
    ]

    assert (
        main(
            [
                "import-immediate",
                "--input",
                str(first),
                "--output",
                str(tmp_path / "x.txt"),
            ]
        )
        == 1
    )
    assert ".json or .csv" in caplog.text
