# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for `uhd_gen size`: learning curve, ceiling, fit, and regime quotas."""
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
from uhd_gen.provenance import snapshot_provenance
from uhd_gen.sizing import (
    allocate,
    ceiling_from_repeats,
    fit_curve,
    miss_at,
    size_for,
    stratified_test_set,
)
from uhd_gen.tests.bench_stub import find_any_bench

UED = "6d2b90f4-8c15-4a37-9e58-04b7c3fa1d62"
KMD = "3f8a1c07-52d9-4e61-b0a4-9c7d61e2830f"
GRAPHS = 150


# --------------------------------------------------------------------------------------
# The pure pieces.
# --------------------------------------------------------------------------------------


def test_the_fit_recovers_a_planted_power_law():
    floor, a, b = 0.12, 3.0, 0.45
    points = [(n, floor + a * n**-b) for n in (50, 100, 200, 400, 800, 1600)]
    fit = fit_curve(points, floor)
    assert fit["floor_source"] == "measured"
    assert fit["a"] == pytest.approx(a, rel=1e-6) and fit["b"] == pytest.approx(
        b, rel=1e-6
    )
    assert size_for(fit, 1 - (floor + a * 3200**-b)) == pytest.approx(3200, rel=1e-6)


def test_an_unknown_ceiling_is_estimated_and_says_so():
    floor, a, b = 0.2, 2.0, 0.5
    points = [(n, floor + a * n**-b) for n in (50, 100, 200, 400, 800, 1600)]
    fit = fit_curve(points, None)
    assert fit["floor_source"] == "estimated"
    assert fit["floor"] == pytest.approx(floor, abs=0.02)


def test_an_unknown_ceiling_recovers_a_high_floor_on_a_flattening_curve():
    """Comparing candidate floors in log space collapses noisy flattening curves to
    floor=0; comparing in miss space recovers the asymptote."""
    floor, a, b = 0.62, 4.0, 0.45
    sizes = (3000, 6000, 12000, 24000, 48000, 60000)
    noise = (0.002, -0.002, 0.001, -0.001, 0.002, -0.001)
    points = [(n, floor + a * n**-b + e) for n, e in zip(sizes, noise)]
    fit = fit_curve(points, None)
    assert fit is not None
    assert fit["floor_source"] == "estimated"
    assert fit["floor"] == pytest.approx(floor, abs=0.05)
    assert fit["b"] > 0.2


def test_a_target_at_or_past_the_ceiling_is_unreachable():
    fit = {"floor": 0.13, "a": 3.0, "b": 0.5}
    assert size_for(fit, 0.87) is None, "the ceiling itself is only approached"
    assert size_for(fit, 0.95) is None
    assert size_for(fit, 0.80) > 0


@pytest.mark.parametrize("b", [0.002, 0.03])
def test_a_near_flat_curve_is_unreachable_rather_than_astronomical(b):
    """b=0.002 overflows a float; b=0.03 asks for ~1e33 shapes. Neither is a plan."""
    fit = {"floor": 0.1, "a": 0.5, "b": b}
    assert size_for(fit, 0.85) is None
    assert size_for({**fit, "b": 0.5}, 0.85) == pytest.approx(100.0)


def test_two_points_are_not_a_curve():
    assert fit_curve([(100, 0.5), (200, 0.4)], 0.1) is None


def test_the_ceiling_scores_repeats_against_the_label_never_the_label_itself():
    label = {"benchmark": "g", "arch": "gfx", "tflops": 100.0}
    same_gpu_again = {"benchmark": "g", "arch": "gfx", "tflops": 104.0}
    other_gpu = {"benchmark": "g", "arch": "gfx", "tflops": 130.0}
    from uhd_gen.dataset.training_table import measurement_key

    key = measurement_key(label)
    labels = {key: ((2, "gpu0"), label)}
    measurements = [
        ((0, "gpu0"), same_gpu_again),
        ((1, "gpu1"), other_gpu),
        ((2, "gpu0"), label),
    ]
    ceiling = ceiling_from_repeats(labels, measurements, "tflops", 0.10, {"g"})
    assert ceiling["repeats"] == 2 and ceiling["repeat_within"] == 0.5
    # 104 vs 100: two errors of ~2.8%; 130 vs 100: two of ~21%. One of each within 10%.
    assert ceiling["within"] == 0.5
    wide = ceiling_from_repeats(
        labels, [((1, "gpu1"), dict(other_gpu, tflops=113.0))], "tflops", 0.10, {"g"}
    )
    assert (wide["repeat_within"], wide["within"]) == (
        0.0,
        1.0,
    ), "13% apart is two measurements ~9% off each: a perfect model is within 10%"
    assert (
        ceiling_from_repeats(labels, [((2, "gpu0"), label)], "tflops", 0.1, {"g"})[
            "within"
        ]
        is None
    )


def test_one_shape_on_two_devices_or_engines_is_scored_as_separate_rows(tmp_path):
    from uhd_gen.sizing import _score

    def row(device, engine, error):
        return {
            "key": ["g", device],
            "engine": engine,
            "signed_relative_error": error,
        }

    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "per_row": [
                    row("mi300", 7, 0.01),
                    row("mi325", 7, 0.30),
                    row("mi300", 9, -0.20),
                ]
            }
        ),
        encoding="utf-8",
    )
    scored = _score(report, 0.1)
    assert scored["rows"] == 3
    assert scored["within"] == pytest.approx(1 / 3)
    assert scored["errors"][("g", "mi325", 7)] == pytest.approx(0.30)


def test_every_regime_reaches_the_floor_before_the_rest_follows_the_misses():
    regimes = {
        "common": {"train": 500, "test": 100, "misses": 40},
        "weak": {"train": 60, "test": 20, "misses": 16},
        "thin": {"train": 4, "test": 2, "misses": 1},
        "unmeasured": {"train": 0, "test": 0, "misses": 0},
    }
    quotas = allocate(300, regimes, floor=30)
    assert sum(quotas.values()) == 300
    assert (
        quotas["unmeasured"] == 30
    ), "a regime nothing has tested gets its floor and no more"
    assert quotas["thin"] >= 26
    # Per test shape, `weak` misses twice as often as `common`, so it gets more.
    assert quotas["weak"] / 20 > quotas["common"] / 100


def test_floors_alone_may_exceed_what_was_asked():
    quotas = allocate(
        10,
        {
            "a": {"train": 0, "test": 0, "misses": 0},
            "b": {"train": 5, "test": 1, "misses": 1},
        },
        floor=30,
    )
    assert quotas == {"a": 30, "b": 25}


def test_the_test_set_is_stratified_and_reproducible():
    shapes = {
        "big": [f"b{i}" for i in range(100)],
        "small": ["s0", "s1", "s2"],
        "one": ["o0"],
    }
    chosen = stratified_test_set(shapes, 0.2, seed=4)
    assert chosen == stratified_test_set(shapes, 0.2, seed=4)
    assert sum(s.startswith("b") for s in chosen) == 20
    assert sum(s.startswith("s") for s in chosen) == 1
    assert "o0" not in chosen, "a regime of one shape cannot give it up"


def test_a_curve_point_publishes_the_fields_of_every_contribution(
    monkeypatch, tmp_path
):
    """A dataset of convolutions and a newer batchnorm contribution: a curve point's subset
    holds rows of both, so it must publish the convolution's fields too, or its proposal
    drops every convolution field the batchnorm never publishes."""
    import uhd_gen.sizing as sizing

    conv = {"contribution_id": "c1", "published": ["graph.flops", "conv.w.dims[0]"]}
    batchnorm = {"contribution_id": "c2", "published": ["graph.flops", "bn.epsilon"]}
    monkeypatch.setattr(
        sizing,
        "dataset_contributions",
        lambda dataset, role, only: (tmp_path, [conv, batchnorm]),
    )
    written = []
    monkeypatch.setattr(
        sizing.store, "add", lambda destination, entry, rows: written.append(entry)
    )
    sizing._write_subset("data", "tflops", [{"row": 1}], tmp_path / "subset")
    assert written[0]["published"] == ["bn.epsilon", "conv.w.dims[0]", "graph.flops"]


# --------------------------------------------------------------------------------------
# The run.
# --------------------------------------------------------------------------------------


def _noise(board: str, graph: str) -> float:
    """Up to +/-8% per (board, shape), a few shapes much worse."""
    digest = hashlib.sha256(f"{board}:{graph}".encode()).digest()
    spread = 0.6 if digest[1] < 20 else 0.16
    return 1.0 + (digest[0] / 255.0 - 0.5) * spread


@pytest.fixture
def store(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    tree = tmp_path / "descriptors"
    tree.mkdir()
    (tree / "engine.ued.json").write_text(
        json.dumps(
            {"version": "1.0", "id": UED, "name": "provider:engine7", "metadata": KMD}
        ),
        encoding="utf-8",
    )
    (tree / "metadata.kmd.json").write_text(
        json.dumps({"version": "1.0", "id": KMD}), encoding="utf-8"
    )
    provenance = snapshot_provenance(tree)
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    with (graphs / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["benchmark", "name", "regime", "phase", "source", "op"])
        for index in range(GRAPHS):
            (graphs / f"{index}.json").write_text(
                json.dumps({"id": f"graph-{index}", "size": index}), encoding="utf-8"
            )
            phase = "decode" if index % 3 == 0 else "append"
            writer.writerow(
                [f"graph-{index}", f"g{index}", phase, phase, "sweep", "toy_op"]
            )
    # Two boards of one kind: their timings differ, their device identity (the hash of the
    # device's properties) does not.
    engine = {"board": "board-a", "kind": "kind-1"}

    def bench(command, environment, log_dir, ordinal, commands, timeout=None):
        commands.append({"argv": command})
        metric = command[command.index("--ranking-metric") + 1]
        graph = json.loads(
            Path(command[command.index("--graph") + 1]).read_text(encoding="utf-8")
        )
        average = (1.0 + math.sqrt(graph["size"])) * _noise(
            engine["board"], graph["id"]
        )
        return {
            "engine_id": 7,
            "engine_name": "provider:engine7",
            "graph_id": graph["id"],
            "graph_key": graph["id"],
            "device_id": engine["kind"],
            "arch": "gfx942",
            "metric": metric,
            "binding": {
                "engine": "provider:engine7",
                "role": "predict_engine",
                "arch": "gfx942",
                "metric": metric,
                "selector_revision": "provider-1",
                "trained_against": {**provenance, "selector_revision": "provider-1"},
            },
            "features": {
                "graph.flops": 2e9 * (graph["size"] + 1),
                "device.cu_count": 120,
            },
            "avgTimeMs": average,
            "robustMeanMs": average * 0.9,
            "stddevMs": 0.01,
            "iters": 30,
            "is_valid": True,
            "selection_mode": "immediate",
            "timing_statistic": "robustMeanMs",
        }

    monkeypatch.setattr("uhd_gen.generate._run_json", bench)
    find_any_bench(monkeypatch)

    def collect(name, board, collected_at, kind="kind-1"):
        from uhd_gen.__main__ import main

        engine["board"] = board
        engine["kind"] = kind
        output = tmp_path / name
        assert (
            main(
                [
                    "generate",
                    "--collect-only",
                    "--graphs",
                    str(graphs),
                    "--descriptor-tree",
                    str(tree),
                    "--engine-id",
                    "7",
                    "--role",
                    "predict_engine",
                    "--output-dir",
                    str(output),
                ]
            )
            == 0
        )
        manifest = json.loads(
            (output / "collection_manifest.json").read_text(encoding="utf-8")
        )
        manifest["collected_at"] = collected_at
        (output / "collection_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return output

    first = collect("col_a", "board-a", "2026-09-28T10:00:00+00:00")
    second = collect("col_b", "board-b", "2026-09-29T10:00:00+00:00")
    return {
        "tree": tree,
        "collections": [first, second],
        "root": tmp_path,
        "collect": collect,
    }


def _dataset(store):
    """The store's collections converted into one dataset (once; conversion is idempotent)."""
    from uhd_gen.dataset import store as datasets

    directory = store["root"] / "store.dataset"
    for collection in store["collections"]:
        datasets.add(directory, *datasets.from_collection(collection))
    return directory


def _size(store, evaluator, name, *extra):
    from uhd_gen.__main__ import main

    output = store["root"] / name
    code = main(
        [
            "size",
            "--dataset",
            str(_dataset(store)),
            "--test-set",
            str(store["root"] / "test_set.json"),
            "--descriptor-tree",
            str(store["tree"]),
            "--engine-id",
            "7",
            "--arch",
            "gfx942",
            "--features",
            "graph.flops",
            "--num-boost-round",
            "30",
            "--early-stopping",
            "5",
            "--eval-fraction",
            "0.1",
            "--sizes",
            "15",
            "30",
            "60",
            "120",
            "--draws",
            "2",
            "--feature-evaluator",
            evaluator,
            "--output-dir",
            str(output),
            *extra,
        ]
    )
    return code, output


def test_a_sizing_run_pins_its_test_set_and_never_trains_on_it(
    store, evaluator, monkeypatch
):
    import uhd_gen.sizing as sizing

    trained_on = []
    real = sizing._write_subset

    def spy(dataset, metric, rows, destination, only=None):
        trained_on.append({row["benchmark"] for row in rows})
        return real(dataset, metric, rows, destination, only)

    monkeypatch.setattr(sizing, "_write_subset", spy)
    code, output = _size(
        store, evaluator, "round1", "--create-test-set", "--target", "0.6"
    )
    assert code == 0
    test_set = json.loads((store["root"] / "test_set.json").read_text(encoding="utf-8"))
    pinned = set(test_set["shapes"])
    assert len(pinned) == 30, "20% of each regime: 10 of 50 decode, 20 of 100 append"
    assert trained_on and not any(subset & pinned for subset in trained_on)
    # Nested within a draw: every smaller subset is a prefix of the larger ones.
    assert trained_on[0] <= trained_on[1] <= trained_on[2]

    report = json.loads((output / "sizing_report.json").read_text(encoding="utf-8"))
    assert report["schema"] == "uhd_gen.sizing/1"
    assert report["training_pool"] == 120 and len(report["curve"]) == 7
    assert (
        report["ceiling"]["repeats"] == 30
    ), "each test shape measured again on the other GPU"
    assert report["ceiling"]["repeat_within"] < report["ceiling"]["within"] < 1
    within = {}
    for point in report["curve"]:
        within.setdefault(point["shapes"], []).append(point["within"])
    assert sum(within[120]) / len(within[120]) > sum(within[15]) / len(
        within[15]
    ), "more shapes, better model: a fixture that does not show this sizes nothing"
    assert report["fit"] is not None
    assert set(report["per_regime"]) == {"decode", "append"}
    quotas = json.loads((output / "regime_quotas.json").read_text(encoding="utf-8"))
    assert set(quotas) == {"toy_op"}
    assert sum(quotas["toy_op"].values()) >= report["recommendation"]["new_shapes"]

    # The second round reuses the pin, and checks the first round's prediction.
    code, second = _size(
        store,
        evaluator,
        "round2",
        "--create-test-set",
        "--previous",
        str(output / "sizing_report.json"),
    )
    assert code == 0
    assert (
        json.loads((store["root"] / "test_set.json").read_text(encoding="utf-8"))
        == test_set
    )
    checked = json.loads((second / "sizing_report.json").read_text(encoding="utf-8"))[
        "previous"
    ]
    assert checked["comparable"] is True
    assert checked["observed_within"] is not None


def test_sizes_that_omit_the_whole_pool_still_train_it(store, evaluator):
    """The whole pool's misses set the quotas and its score is the report's "now"."""
    code, output = _size(
        store, evaluator, "partial", "--create-test-set", "--sizes", "15", "30", "60"
    )
    assert code == 0
    report = json.loads((output / "sizing_report.json").read_text(encoding="utf-8"))
    assert report["training_pool"] in {point["shapes"] for point in report["curve"]}
    quotas = json.loads((output / "regime_quotas.json").read_text(encoding="utf-8"))
    assert sum(quotas["toy_op"].values()) >= report["recommendation"]["new_shapes"]


def test_a_shape_measured_on_two_kinds_of_device_is_one_shape_to_size(
    store, evaluator, monkeypatch
):
    """The pool and every curve point count shapes; a subset takes each drawn shape's
    measurement on every kind of device."""
    import uhd_gen.sizing as sizing

    store["collections"].append(
        store["collect"]("col_c", "board-c", "2026-09-30T10:00:00+00:00", kind="kind-2")
    )
    subsets = []
    real = sizing._write_subset

    def spy(dataset, metric, rows, destination, only=None):
        subsets.append(rows)
        return real(dataset, metric, rows, destination, only)

    monkeypatch.setattr(sizing, "_write_subset", spy)
    code, output = _size(store, evaluator, "kinds", "--create-test-set")
    assert code == 0
    report = json.loads((output / "sizing_report.json").read_text(encoding="utf-8"))
    assert report["training_pool"] == 120, "shapes, not (shape, device) pairs"
    for rows in subsets:
        shapes = {row["benchmark"] for row in rows}
        assert len(rows) == 2 * len(shapes)
        assert {row["device"] for row in rows} == {"kind-1", "kind-2"}


def test_a_target_past_the_measured_ceiling_asks_for_measurement_not_shapes(
    store, evaluator
):
    code, output = _size(
        store, evaluator, "past", "--create-test-set", "--target", "0.99"
    )
    assert code == 0
    recommendation = json.loads(
        (output / "sizing_report.json").read_text(encoding="utf-8")
    )["recommendation"]
    assert recommendation["reachable"] is False
    assert "ceiling" in recommendation["reason"]
    assert recommendation["basis"] == "next_doubling"


def test_without_a_pinned_test_set_nothing_is_sized(store, evaluator, caplog):
    code, output = _size(store, evaluator, "unpinned")
    assert code == 1 and not output.exists()
    assert "--create-test-set" in caplog.text


def _write_predict_engine_dataset(tmp_path, name, rows):
    """Build a real Parquet predict_engine dataset without running hipdnn_bench."""
    from uhd_gen.dataset import store as datasets

    entry = {
        "collected_at": "2026-10-01T00:00:00+00:00",
        "label": name,
        "role": "predict_engine",
        "engine": "provider:engine7",
        "engine_id": 7,
        "engine_name": "provider:engine7",
        "sources": ["tflops"],
        "trained_against": {"ued": {"id": UED}},
        "selector_revision": "provider-1",
        "arches": ["gfx942"],
        "devices": ["kind-1"],
        "graph_count": len(rows),
        "row_counts": {"tflops": len(rows)},
        "published": ["graph.flops"],
        "kernel_fields": [],
        "knob_encodings": {},
        "shipping_knobs": [],
        "collection_knobs": [],
        "graphs": [],
        "commands": [],
        "failed_graphs": [],
        "origin": {"kind": "test"},
        "purpose": "training",
    }
    dataset = tmp_path / f"{name}.dataset"
    datasets.add(dataset, entry, {"tflops": rows})
    return dataset


def _stub_size_subcommands(monkeypatch, error_for):
    """Stub only `generate` and `evaluate` inside `uhd_gen.__main__.main`, so `run_size`
    runs end-to-end without requiring LightGBM or the C++ hipdnn_uhd_features binary."""
    import uhd_gen.__main__ as cli

    real_main = cli.main
    sizes_by_model: dict[str, int] = {}

    def fake_main(argv=None):
        if argv and argv[0] == "generate":
            subset_dir = Path(argv[argv.index("--dataset") + 1])
            model_dir = Path(argv[argv.index("--output-dir") + 1])
            (model_dir / "model").mkdir(parents=True, exist_ok=True)
            from uhd_gen.dataset import store as datasets

            sizes_by_model[str(model_dir / "model")] = len(
                datasets.read_rows(subset_dir)
            )
            return 0
        if argv and argv[0] == "evaluate":
            test_corpus = json.loads(
                Path(argv[argv.index("--input") + 1]).read_text(encoding="utf-8")
            )
            model_dir = argv[argv.index("--model-dir") + 1]
            report_path = Path(argv[argv.index("--output") + 1])
            n = sizes_by_model[model_dir]
            per_row = [
                {
                    "key": [row["benchmark"], row["device"]],
                    "engine": 7,
                    "signed_relative_error": error_for(row, n),
                }
                for row in test_corpus
            ]
            report_path.write_text(json.dumps({"per_row": per_row}), encoding="utf-8")
            return 0
        return real_main(argv)

    monkeypatch.setattr(cli, "main", fake_main)
    return real_main


def test_operations_sharing_regime_labels_are_sized_and_quoted_apart(
    tmp_path, monkeypatch
):
    """Operations in one family share regime names (e.g. conv_fwd and conv_bwd_weights
    both spell dense/depthwise). Sizing must stratify, score, floor, inflate per-op
    yield, and emit regime_quotas.json per (operation, regime) rather than collapsing
    all quotas onto whichever operation appeared first."""
    pytest.importorskip("pyarrow")
    tree = tmp_path / "descriptors"
    tree.mkdir()

    def make_row(op, regime, idx, tflops=10.0):
        return {
            "benchmark": f"{op}-{regime}-{idx}",
            "device": "kind-1",
            "arch": "gfx942",
            "engine": 7,
            "avgTimeMs": 1.0,
            "tflops": tflops,
            "graph.flops": 2e9 * (idx + 1),
            "regime": regime,
            "regime.operation": op,
        }

    # Two measured operations sharing regime names `dense` and `depthwise`:
    # - conv_fwd: 60 dense + 60 depthwise, all usable (100% yield)
    # - conv_bwd_weights: 60 dense + 10 depthwise usable (< floor 30!), plus 30 untimed
    #   rows (70 / 100 = 70% yield) to check per-operation yield inflation.
    rows = (
        [make_row("conv_fwd", "dense", i) for i in range(60)]
        + [make_row("conv_fwd", "depthwise", i) for i in range(60)]
        + [make_row("conv_bwd_weights", "dense", i) for i in range(60)]
        + [make_row("conv_bwd_weights", "depthwise", i) for i in range(10)]
        + [
            make_row("conv_bwd_weights", "dense", 100 + i, tflops=0.0)
            for i in range(30)
        ]
    )
    dataset = _write_predict_engine_dataset(tmp_path, "multi_op", rows)

    # A third operation declared only via --corpus-manifest (0 measured shapes): shares
    # the exact same regime names and must get its own floor under conv_bwd_data.
    unmeasured = tmp_path / "conv_bwd_data_manifest.csv"
    with unmeasured.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["benchmark", "name", "regime", "kernel", "source", "op"])
        writer.writerow(
            ["bwd-data-0", "bd0", "dense", "dense", "sweep", "conv_bwd_data"]
        )
        writer.writerow(
            ["bwd-data-1", "bd1", "depthwise", "depthwise", "sweep", "conv_bwd_data"]
        )

    # Error decreases with training size n; conv_bwd_weights/dense always misses (0.25)
    # at full pool while conv_fwd/dense hits (0.02) for 80% of shapes.
    def error_for(row, n):
        idx = int(row["benchmark"].rsplit("-", 1)[-1])
        if n < 120:
            return 0.25 if (idx % 5) < (4 if n < 50 else 3 if n < 90 else 2) else 0.02
        if row["regime.operation"] == "conv_bwd_weights" and row["regime"] == "dense":
            return 0.25
        return 0.25 if idx % 5 == 0 else 0.02

    real_main = _stub_size_subcommands(monkeypatch, error_for)
    output = tmp_path / "sizing"
    assert (
        real_main(
            [
                "size",
                "--dataset",
                str(dataset),
                "--corpus-manifest",
                str(unmeasured),
                "--test-set",
                str(tmp_path / "test_set.json"),
                "--create-test-set",
                "--descriptor-tree",
                str(tree),
                "--engine-id",
                "7",
                "--arch",
                "gfx942",
                "--sizes",
                "30",
                "60",
                "100",
                "--draws",
                "1",
                "--floor",
                "30",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    report = json.loads((output / "sizing_report.json").read_text(encoding="utf-8"))
    quotas = json.loads((output / "regime_quotas.json").read_text(encoding="utf-8"))
    rec_quotas = report["recommendation"]["regime_quotas"]

    assert set(quotas) == {"conv_fwd", "conv_bwd_weights", "conv_bwd_data"}
    for op in ("conv_fwd", "conv_bwd_weights", "conv_bwd_data"):
        assert set(quotas[op]) == {"dense", "depthwise"}

    # Report keys are qualified by operation when multiple operations exist, and every
    # measured (operation, regime) was stratified into the test set.
    expected_keys = {
        f"{op}/{regime}"
        for op in ("conv_fwd", "conv_bwd_weights", "conv_bwd_data")
        for regime in ("dense", "depthwise")
    }
    assert set(report["per_regime"]) == expected_keys
    assert set(rec_quotas) == expected_keys
    for op in ("conv_fwd", "conv_bwd_weights"):
        for regime in ("dense", "depthwise"):
            assert report["per_regime"][f"{op}/{regime}"]["test"] > 0

    # conv_bwd_weights/depthwise (10 usable -> 8 train, 2 test) gets at least its floor
    # deficit (22) even though conv_fwd/depthwise has 48 train shapes.
    bwd_dw_train = report["per_regime"]["conv_bwd_weights/depthwise"]["train"]
    assert bwd_dw_train == 8
    assert rec_quotas["conv_bwd_weights/depthwise"] >= 30 - bwd_dw_train

    # Equal-sized shared regime `dense`: conv_bwd_weights misses 100% vs conv_fwd's 20%
    # and gets a strictly larger quota.
    assert report["per_regime"]["conv_bwd_weights/dense"]["within"] == pytest.approx(
        0.0
    )
    assert report["per_regime"]["conv_fwd/dense"]["within"] > 0.5
    assert rec_quotas["conv_bwd_weights/dense"] > rec_quotas["conv_fwd/dense"]

    # Per-operation usable-row rate inflation: conv_fwd (100% usable) is uninflated,
    # conv_bwd_weights (70% usable) is inflated by 1 / 0.7, and unmeasured conv_bwd_data
    # falls back to the global usable-row rate (190 / 220).
    assert quotas["conv_fwd"]["dense"] == rec_quotas["conv_fwd/dense"]
    assert quotas["conv_bwd_weights"]["dense"] == math.ceil(
        rec_quotas["conv_bwd_weights/dense"] / 0.7
    )
    assert quotas["conv_bwd_data"]["dense"] == math.ceil(30 / (190 / 220))


def test_single_operation_keeps_bare_report_keys_and_warns_when_op_missing(
    tmp_path, monkeypatch, caplog
):
    """Single-operation datasets keep bare regime keys in sizing_report.json for
    backwards compatibility; missing regime.operation warns before writing 'unknown'."""
    pytest.importorskip("pyarrow")
    tree = tmp_path / "descriptors"
    tree.mkdir()

    rows = [
        {
            "benchmark": f"g-{i}",
            "device": "kind-1",
            "arch": "gfx942",
            "engine": 7,
            "avgTimeMs": 1.0,
            "tflops": 10.0,
            "graph.flops": 2e9 * (i + 1),
            "regime": "decode" if i % 2 == 0 else "append",
        }
        for i in range(60)
    ]
    dataset = _write_predict_engine_dataset(tmp_path, "no_op", rows)
    real_main = _stub_size_subcommands(
        monkeypatch, lambda row, n: 0.25 if n < 40 else 0.02
    )
    output = tmp_path / "sizing"
    with caplog.at_level("WARNING"):
        assert (
            real_main(
                [
                    "size",
                    "--dataset",
                    str(dataset),
                    "--test-set",
                    str(tmp_path / "test_set.json"),
                    "--create-test-set",
                    "--descriptor-tree",
                    str(tree),
                    "--engine-id",
                    "7",
                    "--arch",
                    "gfx942",
                    "--sizes",
                    "15",
                    "30",
                    "48",
                    "--draws",
                    "1",
                    "--output-dir",
                    str(output),
                ]
            )
            == 0
        )

    report = json.loads((output / "sizing_report.json").read_text(encoding="utf-8"))
    quotas = json.loads((output / "regime_quotas.json").read_text(encoding="utf-8"))
    assert set(report["per_regime"]) == {"decode", "append"}
    assert set(quotas) == {"unknown"}
    assert "unknown" in caplog.text
