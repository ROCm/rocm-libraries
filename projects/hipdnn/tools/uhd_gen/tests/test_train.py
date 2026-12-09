# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`train` fits only what the runtime will score the way it was fitted."""
import json

import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("flatbuffers")
pytest.importorskip("pandas")

from uhd_gen.__main__ import main  # noqa: E402
from uhd_gen.tests.model_bin import ENCODING_FLAGS, encoding_of  # noqa: E402

UED = "6d2b90f4-8c15-4a37-9e58-04b7c3fa1d62"
KMD = "3f8a1c07-52d9-4e61-b0a4-9c7d61e2830f"
DQ_KMD = "d48a31bc-6e07-4d95-b1f2-3a8c0e5792d6"


def _l1_corpus(path, metric="tflops"):
    rows = []
    for index in range(10):
        binding = {
            "engine": "probe:A",
            "role": "predict_engine",
            "metric": metric,
            "arch": "gfx942",
            "selector_revision": "probe-1",
            "trained_against": {"selector_revision": "probe-1"},
        }
        rows.append(
            {
                "engine_id": 1,
                "engine_name": "probe:A",
                "graph_id": f"g{index}",
                "graph_key": f"g{index}",
                "device_id": "board",
                "arch": "gfx942",
                "binding": binding,
                "metric": metric,
                "features": {
                    "graph.flops": 1e12 + index * 1e10,
                    "graph.nodes[0].x.dims[0]": index + 1,
                },
                "avgTimeMs": 1 + index * 0.1,
                "robustMeanMs": 1 + index * 0.1,
                "is_valid": True,
                "selection_mode": "immediate",
                "timing_statistic": "robustMeanMs",
            }
        )
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def _l1_arguments(corpus, output, *extra):
    """`uhd_gen train`'s arguments for a small L1 model."""
    return [
        "--role",
        "predict_engine",
        "--engine",
        "probe:A",
        "--input",
        str(corpus),
        "--output-dir",
        str(output),
        "--features",
        "graph.flops",
        "graph.nodes[0].x.dims[0]",
        "--num-boost-round",
        "2",
        "--early-stopping",
        "1",
        *extra,
    ]


def _l1_train(corpus, output, *extra):
    return main(["train", *_l1_arguments(corpus, output, *extra)])


def test_a_bad_source_date_epoch_fails_training_before_anything_is_written(
    tmp_path, evaluator, monkeypatch, caplog
):
    """The stamp is resolved with the other inputs: exit 1 and no partial model."""
    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "soon")
    assert (
        _l1_train(
            corpus,
            tmp_path / "model",
            "--metric",
            "tflops",
            "--feature-evaluator",
            evaluator,
        )
        == 1
    )
    assert "SOURCE_DATE_EPOCH" in caplog.text
    assert not (tmp_path / "model").exists()


def _trained_version(output):
    return json.loads((output / "heuristic.uhd.json").read_text("utf-8"))["version"]


def test_an_unslotted_model_stays_uhd_1_0(tmp_path, evaluator):
    """Unslotted output is byte-for-byte what it was before slots: no 1.1 stamp."""
    corpus = _l1_corpus(tmp_path / "corpus.json")
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0
    assert _trained_version(output) == "1.0"


def test_train_reads_an_optional_attribute_through_its_default(tmp_path, evaluator):
    """RFC 0019 §6.7 and §6.8 item 9: rows whose graph left the SDPA scale unset train on the
    1.0 the runtime reads, and the signature and hash the model records are the wrapped ones.
    """
    from uhd_gen.features import compute_features_hash

    scale = "graph.nodes[0].attn_scale_value"
    corpus = _l1_corpus(tmp_path / "corpus.json")
    rows = json.loads(corpus.read_text(encoding="utf-8"))
    for index, row in enumerate(rows):
        if index % 2:
            row["features"][scale] = 0.125
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert (
        _l1_train(
            corpus,
            output,
            "--features",
            "graph.flops",
            "graph.nodes[0].x.dims[0]",
            scale,
            "--feature-evaluator",
            evaluator,
        )
        == 0
    )

    descriptor = json.loads((output / "heuristic.uhd.json").read_text(encoding="utf-8"))
    assert descriptor["features_signature"] == [
        "$graph.flops",
        "$graph.nodes[0].x.dims[0]",
        {"value_or_default": ["$" + scale, 1.0]},
    ]
    assert descriptor["features_hash"] == compute_features_hash(
        descriptor["features_signature"], None, evaluator
    )


def test_a_requested_optional_column_no_row_publishes_is_still_a_missing_column(
    tmp_path, evaluator, caplog
):
    """Wrapping reads every optional feature through a default, so a column no row publishes
    would train as a constant: the check for missing columns looks at what was requested.
    """
    corpus = _l1_corpus(tmp_path / "corpus.json")
    code = _l1_train(
        corpus,
        tmp_path / "model",
        "--features",
        "graph.flops",
        "graph.nodes[0].x.dims[0]",
        "graph.nodes[0].attn_scale_value",
        "--feature-evaluator",
        evaluator,
    )
    assert code == 1
    assert "Missing feature columns" in caplog.text
    assert "graph.nodes[0].attn_scale_value" in caplog.text
    assert not (tmp_path / "model").exists()


def test_a_model_trained_against_every_slots_kmd_is_uhd_1_1(tmp_path, evaluator):
    """A slotted engine's L1 model records `kmds`, which only UHD 1.1 may carry; the
    snapshot is replayed with `--provenance`, so no GPU or descriptor tree is needed."""
    provenance = {
        "ued": {"id": UED, "revision": "1.0"},
        "kmds": [
            {"slot": "prep", "id": KMD, "revision": "1.0"},
            {"slot": "dq", "id": DQ_KMD, "revision": "1.0"},
        ],
        "umd": [],
    }
    corpus = _l1_corpus(tmp_path / "corpus.json")
    rows = json.loads(corpus.read_text("utf-8"))
    for row in rows:
        row["binding"]["trained_against"] = provenance
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    snapshot = tmp_path / "provenance.json"
    snapshot.write_text(json.dumps(provenance), encoding="utf-8")
    output = tmp_path / "model"
    assert (
        _l1_train(
            corpus,
            output,
            "--provenance",
            str(snapshot),
            "--feature-evaluator",
            evaluator,
        )
        == 0
    )
    assert _trained_version(output) == "1.1"


def test_a_model_that_records_a_codegen_revision_is_uhd_1_2(tmp_path, evaluator):
    """`trained_against.codegen_revision` is a UHD 1.2 key: a model whose measurements
    agree on one records it and is written as 1.2."""
    corpus = _l1_corpus(tmp_path / "corpus.json")
    rows = json.loads(corpus.read_text("utf-8"))
    for row in rows:
        row["binding"]["trained_against"]["codegen_revision"] = "cg-A"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0
    descriptor = json.loads((output / "heuristic.uhd.json").read_text("utf-8"))
    assert descriptor["version"] == "1.2"
    assert descriptor["trained_against"]["codegen_revision"] == "cg-A"


def test_a_catalog_ranker_records_no_codegen_revision_from_its_snapshot(
    tmp_path, evaluator
):
    """RFC 0019.13: an L2 ranker records no codegen revision, so a `--provenance`
    snapshot copied from a runtime binding still trains a 1.0 UHD."""
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "ued": {"id": UED, "revision": "1.0"},
                "kmd": {"id": KMD, "revision": "1.0"},
                "umd": [],
                "codegen_revision": "cg-A",
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "benchmark": f"p{problem}",
            "device": "board",
            "kernel": f"k{variant}",
            "kernel.variant": variant,
            "graph.size": problem + 1,
            "tflops": 20.0 + problem + variant,
        }
        for problem in range(10)
        for variant in range(2)
    ]
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert (
        main(
            [
                "train",
                "--input",
                str(corpus),
                "--output-dir",
                str(output),
                "--provenance",
                str(provenance),
                "--features",
                "kernel.variant",
                "graph.size",
                "--metric",
                "tflops",
                "--num-boost-round",
                "2",
                "--early-stopping",
                "1",
                "--feature-evaluator",
                evaluator,
            ]
        )
        == 0
    )
    descriptor = json.loads((output / "heuristic.uhd.json").read_text(encoding="utf-8"))
    assert descriptor["version"] == "1.0"
    assert "codegen_revision" not in descriptor["trained_against"]


def test_rows_collected_under_another_metric_cannot_train_a_model(
    tmp_path, evaluator, caplog
):
    """Rows describe what their own metric's selector picked; the refusal names both."""
    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    assert (
        _l1_train(
            corpus,
            tmp_path / "model",
            "--metric",
            "time",
            "--feature-evaluator",
            evaluator,
        )
        == 1
    )
    assert "'tflops'" in caplog.text and "'time'" in caplog.text
    assert not (tmp_path / "model").exists()
    assert (
        _l1_train(
            corpus,
            tmp_path / "model",
            "--metric",
            "tflops",
            "--feature-evaluator",
            evaluator,
        )
        == 0
    )


def test_a_grouped_engine_prediction_model_is_refused_before_fitting(tmp_path, caplog):
    """The runtime scores only the root ensemble of an L1 model."""
    corpus = _l1_corpus(tmp_path / "corpus.json")
    assert (
        _l1_train(
            corpus,
            tmp_path / "model",
            "--metric",
            "tflops",
            "--group-by-feature",
            "graph.nodes[0].x.dims[0]",
        )
        == 1
    )
    assert "--group-by-feature is not supported for predict_engine" in caplog.text
    assert not (tmp_path / "model").exists()


@pytest.mark.parametrize("categories", [("1", "2"), ("A", "B")])
def test_grouped_export_keys_each_group_by_the_code_the_feature_row_carries(
    tmp_path, evaluator, categories
):
    """The runtime routes by the string feature's categorical code, not float(raw)."""
    from hipdnn_flatbuffers_sdk.data_objects.GbdtModel import GbdtModelT

    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "ued": {"id": UED, "revision": "1.0"},
                "kmd": {"id": KMD, "revision": "1.0"},
                "umd": [],
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "benchmark": f"p{problem}",
            "device": "board",
            "kernel": f"{raw}-k{variant}",
            "kernel.solver": raw,
            "kernel.variant": variant,
            "graph.size": problem + 1,
            "tflops": 20 + 60 * code + problem + variant,
        }
        for problem in range(10)
        for code, raw in enumerate(categories)
        for variant in range(2)
    ]
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert (
        main(
            [
                "train",
                "--input",
                str(corpus),
                "--output-dir",
                str(output),
                "--provenance",
                str(provenance),
                "--features",
                "kernel.solver",
                "kernel.variant",
                "graph.size",
                "--group-by-feature",
                "kernel.solver",
                "--metric",
                "tflops",
                "--num-boost-round",
                "2",
                "--early-stopping",
                "1",
                "--feature-evaluator",
                evaluator,
            ]
        )
        == 0
    )

    encoding = json.loads((output / "heuristic.uhd.json").read_text(encoding="utf-8"))[
        "categorical_encoding"
    ]
    model = GbdtModelT.InitFromPackedBuf(
        bytearray((output / "model.bin").read_bytes()), 0
    )
    assert sorted(group.value for group in model.groups) == sorted(
        float(code) for code in encoding["$kernel.solver"].values()
    )
    assert (
        json.loads((output / "train_manifest.json").read_text(encoding="utf-8"))[
            "group_models"
        ]
        == 2
    )


def _manifest(output):
    return json.loads((output / "train_manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("suffix", [".json", ".csv", ".parquet"])
def test_a_catalog_row_checked_numerically_wrong_never_trains(
    tmp_path, evaluator, suffix
):
    """RFC 0019 §13.2: a wrong candidate is never a label; null (unchecked) trains."""
    pd = pytest.importorskip("pandas")
    if suffix == ".parquet":
        pytest.importorskip("pyarrow")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "ued": {"id": UED, "revision": "1.0"},
                "kmd": {"id": KMD, "revision": "1.0"},
                "umd": [],
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "benchmark": f"p{problem}",
            "device": "board",
            "kernel": f"k{variant}",
            "kernel.variant": variant,
            "graph.size": problem + 1,
            "is_valid": True,
            "numerically_valid": None if problem % 2 else True,
            "validation": "no_reference" if problem % 2 else "agrees_with_catalog",
            "tflops": 20.0 + problem + variant,
        }
        for problem in range(10)
        for variant in range(2)
    ]
    rows[0].update(
        numerically_valid=False, validation="output_mismatch: tensor 'Y'", tflops=195.2
    )
    corpus = tmp_path / f"corpus{suffix}"
    if suffix == ".json":
        corpus.write_text(json.dumps(rows), encoding="utf-8")
    elif suffix == ".csv":
        pd.DataFrame(rows).to_csv(corpus, index=False)
    else:
        pd.DataFrame(rows).to_parquet(corpus, index=False)
    output = tmp_path / "model"
    assert (
        main(
            [
                "train",
                "--input",
                str(corpus),
                "--output-dir",
                str(output),
                "--provenance",
                str(provenance),
                "--features",
                "kernel.variant",
                "graph.size",
                "--metric",
                "tflops",
                "--num-boost-round",
                "2",
                "--early-stopping",
                "1",
                "--feature-evaluator",
                evaluator,
            ]
        )
        == 0
    )
    assert _manifest(output)["num_samples"] == len(rows) - 1


def test_an_immediate_pick_checked_numerically_wrong_never_trains(tmp_path, evaluator):
    """The L1 verdict survives import and the row is excluded from the labels."""
    corpus = _l1_corpus(tmp_path / "corpus.json")
    rows = json.loads(corpus.read_text(encoding="utf-8"))
    rows[0].update(numerically_valid=False, validation="output_mismatch: wrong output")
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert (
        _l1_train(
            corpus, output, "--metric", "tflops", "--feature-evaluator", evaluator
        )
        == 0
    )
    assert _manifest(output)["num_samples"] == len(rows) - 1


def test_a_model_records_each_timing_basis_and_quality_of_a_mixed_corpus(
    tmp_path, evaluator
):
    """Rows collected under a floor beside rows timed at the bench's defaults: the train
    manifest counts each basis, whole-number options as whole numbers though the frame
    holds them beside missing values, and each timing quality by its own rows."""
    from uhd_gen.bench_timing import BENCH_DEFAULTS

    corpus = _l1_corpus(tmp_path / "corpus.json")
    rows = json.loads(corpus.read_text(encoding="utf-8"))
    floored = {
        "benchMinTimedMs": 5.0,
        "benchWarmup": 20,
        "benchMaxIterations": 200,
        "timedTotalMs": 5.25,
    }
    for index, row in enumerate(rows):
        if index < 4:
            row.update(floored)
        row["timing_quality"] = "unstalled" if index % 3 == 0 else "device_only"
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0

    manifest = _manifest(output)
    assert manifest["num_samples"] == len(rows)
    assert manifest["bench_timing"] == [
        {"bench_options": BENCH_DEFAULTS, "rows": 6},
        {
            "bench_options": {
                **BENCH_DEFAULTS,
                "min_timed_ms": 5.0,
                "warmup": 20,
                "max_iterations": 200,
                "max_timed_iterations": 10000,
            },
            "rows": 4,
        },
    ]
    for basis in manifest["bench_timing"]:
        options = basis["bench_options"]
        assert type(options["warmup"]) is int and type(options["max_iterations"]) is int
    assert manifest["timing_quality"] == {"device_only": 6, "unstalled": 4}


def test_an_imported_floored_bench_response_trains_on_its_own_timing_basis(
    tmp_path, evaluator
):
    """`import-immediate` of raw `--collect-immediate` responses keeps the options they
    report, so the model records the floor its labels were timed under and the cap on its
    timings: a floor capped at 50 timings is not the basis of one capped at the default.
    """
    from uhd_gen.bench_timing import BENCH_DEFAULTS

    rows = json.loads(_l1_corpus(tmp_path / "rows.json").read_text(encoding="utf-8"))
    for index, row in enumerate(rows):
        row.update(
            min_timed_ms=5.0,
            max_timed_iterations=50 if index < 3 else 10000,
            timed_total_ms=5.02,
            warmup_iterations=10,
            stability_threshold=0.05000000074505806,
            max_iterations=100,
        )
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps(rows), encoding="utf-8")
    corpus = tmp_path / "corpus.json"
    assert (
        main(["import-immediate", "--input", str(responses), "--output", str(corpus)])
        == 0
    )
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0

    floored = {**BENCH_DEFAULTS, "min_timed_ms": 5.0}
    assert _manifest(output)["bench_timing"] == [
        {"bench_options": {**floored, "max_timed_iterations": 50}, "rows": 3},
        {
            "bench_options": {**floored, "max_timed_iterations": 10000},
            "rows": len(rows) - 3,
        },
    ]


def test_the_floor_s_cap_is_no_part_of_an_unfloored_rows_timing_basis():
    """Without a floor the bench applies no cap, so a row's recorded cap does not split the
    basis of rows timed without one."""
    import pandas as pd

    from uhd_gen.bench_timing import BENCH_DEFAULTS, training_bases

    frame = pd.DataFrame(
        [
            {"benchMaxTimedIterations": 50},
            {"benchMaxTimedIterations": 10000},
            {"benchMaxTimedIterations": None},
            {"benchMinTimedMs": 0.0, "benchMaxTimedIterations": 50},
        ]
    )
    assert training_bases(frame) == [{"bench_options": BENCH_DEFAULTS, "rows": 4}]


def test_train_prints_the_promote_command_for_its_output(tmp_path, evaluator, capsys):
    """The printed command runs as written: the directory the model is in, and python3."""
    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0
    printed = capsys.readouterr().out
    assert f"Install: python3 -m uhd_gen promote --model-dir {output} " in printed


def test_a_caller_that_installs_the_model_itself_gets_no_hint(
    tmp_path, evaluator, capsys
):
    """`generate` trains through `train()` and prints the model's final path instead."""
    from uhd_gen.__main__ import train

    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    output = tmp_path / "quiet"
    assert train(_l1_arguments(corpus, output, "--feature-evaluator", evaluator)) == 0
    assert (output / "heuristic.uhd.json").is_file()
    assert "Install:" not in capsys.readouterr().out


def test_the_model_is_fitted_in_the_space_its_descriptor_declares(tmp_path, evaluator):
    """The runtime inverts a model's raw output through the transform its descriptor names
    (exp for `log`). A model fitted on the target itself would then report e^target, and one
    declaring another transform would invert a log fit wrongly."""
    import numpy as np
    import pandas as pd

    from uhd_gen import score_transform
    from uhd_gen.train_uhd import train_model

    labels = np.array([50.0, 100.0, 150.0])
    frame = pd.DataFrame({"x": np.repeat([1.0, 2.0, 3.0], 100)})
    frame["tflops"] = frame["x"] * 50.0
    model = train_model(
        frame, ["x"], "tflops", num_boost_round=200, early_stopping_rounds=20
    )
    X = np.array([[1.0], [2.0], [3.0]])
    # Noiseless and converged: the fit is the transformed label (within 0.1% with LightGBM
    # 4.7; 1% leaves room for another version), far from the label itself.
    np.testing.assert_allclose(model.predict(X), np.log(labels), rtol=1e-2)
    predicted = score_transform.inverse(model.predict(X), score_transform.TRAINED)
    np.testing.assert_allclose(predicted, labels, rtol=1e-2)

    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    output = tmp_path / "model"
    assert _l1_train(corpus, output, "--feature-evaluator", evaluator) == 0
    descriptor = json.loads((output / "heuristic.uhd.json").read_text(encoding="utf-8"))
    assert descriptor["score"]["transform"] == score_transform.TRAINED == "log"
    assert _manifest(output)["score_transform"] == "log"


def test_cross_validation_never_splits_a_shape_across_devices(monkeypatch):
    """A shape validated on one GPU while trained on another is not unseen."""
    import numpy as np
    import pandas as pd

    from uhd_gen import train_uhd

    captured = {}
    real_cv = train_uhd.lgb.cv

    def capture(params, train_set, **kwargs):
        captured["folds"] = kwargs["folds"]
        return real_cv(params, train_set, **kwargs)

    monkeypatch.setattr(train_uhd.lgb, "cv", capture)
    frame = pd.DataFrame(
        [
            {
                "benchmark": f"g{shape}",
                "device": device,
                "m": shape,
                "tflops": 1.0 + shape,
            }
            for shape in range(20)
            for device in ("mi300x", "mi325x")
        ]
    )
    train_uhd.train_model(
        frame, ["m"], "tflops", ["benchmark", "device"], num_boost_round=5
    )

    shapes = frame["benchmark"].to_numpy()
    for train, valid in captured["folds"]:
        assert set(shapes[train]) & set(shapes[valid]) == set()
    assert np.unique(shapes).size == 20


def test_a_non_finite_numeric_feature_is_refused_before_fitting():
    """LightGBM would treat NaN as missing and route it by a default; a feature column the
    runtime evaluates to a number must hold one."""
    import numpy as np
    import pandas as pd

    from uhd_gen.train_uhd import build_feature_matrix

    frame = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [1.0, 2.0, np.inf]})
    with pytest.raises(ValueError, match="'x' contains non-finite"):
        build_feature_matrix(frame, ["x"])
    with pytest.raises(ValueError, match="'y' contains non-finite"):
        build_feature_matrix(frame, ["y"])


def test_the_model_is_fitted_for_the_round_early_stopping_chose():
    """Cross-validation picks the round; the final fit stops there, not at the budget."""
    import numpy as np
    import pandas as pd

    from uhd_gen.train_uhd import train_model

    frame = pd.DataFrame({"x": np.repeat([1.0, 2.0, 3.0], 100)})
    frame["tflops"] = frame["x"] * 50.0
    budget = 2000
    model = train_model(
        frame, ["x"], "tflops", num_boost_round=budget, early_stopping_rounds=5
    )
    assert 0 < model.num_trees() < budget


@pytest.mark.parametrize(("flags", "written"), ENCODING_FLAGS)
def test_the_encoding_flags_choose_how_model_bin_stores_its_trees(
    tmp_path, evaluator, flags, written
):
    corpus = _l1_corpus(tmp_path / "corpus.json", metric="tflops")
    output = tmp_path / "model"
    assert (
        _l1_train(
            corpus,
            output,
            "--metric",
            "tflops",
            "--feature-evaluator",
            evaluator,
            *flags,
        )
        == 0
    )
    assert encoding_of(output / "model.bin") == written
