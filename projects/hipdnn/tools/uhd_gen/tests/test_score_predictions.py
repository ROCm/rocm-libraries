# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`reproduce/score_predictions.py` asks whether the engine predicted best ran best."""
from __future__ import annotations

import json

import pytest

pd = pytest.importorskip("pandas")

from uhd_gen.reproduce.score_predictions import main  # noqa: E402


def _measured(path, engine, metric, rows):
    """An L1 corpus.csv of (graph, tflops, avgTimeMs) rows collected under `metric`."""
    binding = json.dumps({"engine": engine, "metric": metric})
    pd.DataFrame(
        [
            {
                "engine_name": engine,
                "benchmark": f"id-{graph}",
                "binding": binding,
                "tflops": tflops,
                "avgTimeMs": ms,
            }
            for graph, tflops, ms in rows
        ]
    ).to_csv(path, index=False)
    return path


def _run(monkeypatch, tmp_path, predictions, measured, *extra):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "graphs": [
                    {"benchmark": f"id-{g}", "name": g, "regime": regime}
                    for g, regime in (("g1", "short"), ("g2", "long"), ("g3", "long"))
                ]
            }
        ),
        encoding="utf-8",
    )
    predicted = tmp_path / "predictions.json"
    predicted.write_text(json.dumps(predictions), encoding="utf-8")
    report = tmp_path / "report.json"
    arguments = ["score_predictions", "--manifest", str(manifest)]
    arguments += ["--predictions", str(predicted), "--report", str(report), *extra]
    for path in measured:
        arguments += ["--measured", str(path)]
    monkeypatch.setattr("sys.argv", arguments)
    code = main()
    rows = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
    return code, rows


def _predict(engine, metric, values):
    return [
        {"graph": graph, "engine": engine, "metric": metric, "value": value}
        for graph, value in values.items()
    ]


def test_a_wrong_pick_costs_the_shortfall_of_the_engine_it_chose(monkeypatch, tmp_path):
    measured = [
        _measured(
            tmp_path / "a.csv", "A", "tflops", [("g1", 100, 1.0), ("g2", 50, 2.0)]
        ),
        _measured(
            tmp_path / "b.csv", "B", "tflops", [("g1", 80, 1.2), ("g2", 200, 0.5)]
        ),
    ]
    predictions = _predict("A", "tflops", {"g1": 90, "g2": 90}) + _predict(
        "B", "tflops", {"g1": 70, "g2": 60}
    )
    code, rows = _run(monkeypatch, tmp_path, predictions, measured)
    assert code == 0
    by_graph = {row["graph"]: row for row in rows}
    assert by_graph["g1"]["agree"] and by_graph["g1"]["regret"] == 0
    assert by_graph["g2"]["predicted_winner"] == "A"
    assert by_graph["g2"]["measured_winner"] == "B"
    assert by_graph["g2"]["regret"] == pytest.approx(
        0.75
    ), "50 TFLOPS where 200 was there"
    assert by_graph["g2"]["regime"] == "long"


def test_lower_wins_for_time_and_rows_count_only_under_their_own_metric(
    monkeypatch, tmp_path
):
    """A's `tflops` collection ran g1 in 0.1 ms; only its `time` collection counts for time."""
    measured = [
        _measured(tmp_path / "a1.csv", "A", "tflops", [("g1", 900, 0.1)]),
        _measured(tmp_path / "a2.csv", "A", "time", [("g1", 300, 2.0)]),
        _measured(tmp_path / "b2.csv", "B", "time", [("g1", 400, 1.0)]),
    ]
    predictions = _predict("A", "time", {"g1": 0.5}) + _predict(
        "B", "time", {"g1": 1.5}
    )
    code, rows = _run(monkeypatch, tmp_path, predictions, measured)
    assert code == 0 and len(rows) == 1
    assert rows[0]["measured_winner"] == "B" and rows[0]["predicted_winner"] == "A"
    assert rows[0]["regret"] == pytest.approx(1.0), "2.0 ms where 1.0 ms was there"


def test_nothing_contested_is_a_failure_not_an_empty_pass(monkeypatch, tmp_path):
    measured = [_measured(tmp_path / "a.csv", "A", "tflops", [("g1", 100, 1.0)])]
    predictions = _predict("A", "tflops", {"g1": 90}) + _predict(
        "B", "tflops", {"g1": 95}
    )
    code, rows = _run(monkeypatch, tmp_path, predictions, measured)
    assert code == 1 and rows is None


def test_a_collection_that_names_no_metric_is_refused(monkeypatch, tmp_path):
    unbound = tmp_path / "a.csv"
    pd.DataFrame([{"engine_name": "A", "benchmark": "id-g1", "tflops": 1.0}]).to_csv(
        unbound, index=False
    )
    with pytest.raises(SystemExit, match="no binding column"):
        _run(monkeypatch, tmp_path, _predict("A", "tflops", {"g1": 1}), [unbound])


def test_64_bit_benchmark_keys_join_when_a_blank_key_would_make_the_column_float(
    monkeypatch, tmp_path
):
    """Keys are 64-bit hashes; with a blank key, pandas reads a column of keys below 2^63 as
    float, whose rounding no longer matches the manifest, and A would silently drop out. The
    manifest holds them as JSON numbers, which must join the corpus's text keys too.
    """
    big, small = "1234567890123456789", "1234"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "graphs": [
                    {"benchmark": int(big), "name": "g1", "regime": "r"},
                    {"benchmark": int(small), "name": "g2", "regime": "r"},
                ]
            }
        ),
        encoding="utf-8",
    )
    binding = {e: json.dumps({"engine": e, "metric": "tflops"}) for e in "AB"}
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    rows_a = [(big, 100.0), (small, 100.0), ("", 1.0)]
    pd.DataFrame(
        [
            {"engine_name": "A", "benchmark": k, "binding": binding["A"], "tflops": t}
            for k, t in rows_a
        ]
    ).to_csv(a, index=False)
    pd.DataFrame(
        [
            {
                "engine_name": "B",
                "benchmark": k,
                "binding": binding["B"],
                "tflops": 50.0,
            }
            for k in (big, small)
        ]
    ).to_csv(b, index=False)
    predicted = tmp_path / "predictions.json"
    predicted.write_text(
        json.dumps(
            _predict("A", "tflops", {"g1": 1, "g2": 1})
            + _predict("B", "tflops", {"g1": 2, "g2": 2})
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "score_predictions",
            "--manifest",
            str(manifest),
            "--predictions",
            str(predicted),
            "--measured",
            str(a),
            "--measured",
            str(b),
            "--report",
            str(report),
        ],
    )
    assert main() == 0
    rows = {row["graph"]: row for row in json.loads(report.read_text(encoding="utf-8"))}
    assert set(rows) == {"g1", "g2"}
    assert rows["g1"]["measured_winner"] == "A", "A's 64-bit key matched the manifest"


def _swept(path, rows):
    """An L2 sweep corpus.csv of (graph, kernel, valid, tflops, avgTimeMs) rows."""
    pd.DataFrame(
        [
            {
                "benchmark": f"id-{graph}",
                "kernel": kernel,
                "is_valid": valid,
                "tflops": tflops,
                "avgTimeMs": ms,
            }
            for graph, kernel, valid, tflops, ms in rows
        ]
    ).to_csv(path, index=False)
    return path


def test_tuning_adds_the_configuration_left_behind_and_the_best_any_engine_reaches(
    monkeypatch, tmp_path
):
    """g1: A is picked and wins untuned (100 vs 80), but A tunes to 120 and B to 160.

    The pick's configuration regret is A's own shortfall (100 of 120); the total regret is
    against B tuned (100 of 160). An invalid configuration never counts, however fast; C has
    no sweep, so it enters untuned and g1 is not fully tuned.
    """
    measured = [
        _measured(tmp_path / "a.csv", "A", "tflops", [("g1", 100, 1.0)]),
        _measured(tmp_path / "b.csv", "B", "tflops", [("g1", 80, 1.25)]),
        _measured(tmp_path / "c.csv", "C", "tflops", [("g1", 50, 2.0)]),
    ]
    predictions = (
        _predict("A", "tflops", {"g1": 90})
        + _predict("B", "tflops", {"g1": 70})
        + _predict("C", "tflops", {"g1": 10})
    )
    sweeps = [
        "A=" + str(_swept(tmp_path / "a2.csv", [("g1", "k1", True, 120, 0.8)])),
        "B="
        + str(
            _swept(
                tmp_path / "b2.csv",
                [("g1", "k1", True, 160, 0.6), ("g1", "k2", False, 999, 0.1)],
            )
        ),
    ]
    extra = [argument for sweep in sweeps for argument in ("--tuned", sweep)]
    code, rows = _run(monkeypatch, tmp_path, predictions, measured, *extra)
    assert code == 0 and len(rows) == 1
    row = rows[0]
    assert row["agree"] and row["regret"] == 0, "untuned, A was the right pick"
    assert row["tuned_winner"] == "B"
    assert row["config_regret"] == pytest.approx(1 - 100 / 120)
    assert row["total_regret"] == pytest.approx(1 - 100 / 160)
    assert row["all_tuned"] is False, "C has no sweep"


def test_a_sweep_slower_than_the_untuned_pick_never_adds_regret(monkeypatch, tmp_path):
    """Timing noise: A's sweep reached 95 where its own pick ran 100."""
    measured = [
        _measured(tmp_path / "a.csv", "A", "tflops", [("g1", 100, 1.0)]),
        _measured(tmp_path / "b.csv", "B", "tflops", [("g1", 80, 1.25)]),
    ]
    predictions = _predict("A", "tflops", {"g1": 90}) + _predict(
        "B", "tflops", {"g1": 70}
    )
    sweep = "A=" + str(_swept(tmp_path / "a2.csv", [("g1", "k1", True, 95, 1.05)]))
    code, rows = _run(monkeypatch, tmp_path, predictions, measured, "--tuned", sweep)
    assert code == 0
    assert rows[0]["config_regret"] == 0 and rows[0]["total_regret"] == 0


def test_an_engine_without_a_model_shows_what_the_heuristic_loses_for_want_of_one(
    monkeypatch, tmp_path
):
    """C is measured but never predicted, so the heuristic can never pick it.

    g1: A (picked, 100) beats B (80) but C ran 200, and tunes to 250. g2: only A is modelled,
    so nothing is contested, but C (50) is slower: no loss. g3 has no engine without a model
    and stays an ordinary contested graph.
    """
    measured = [
        _measured(
            tmp_path / "a.csv",
            "A",
            "tflops",
            [("g1", 100, 1.0), ("g2", 100, 1.0), ("g3", 90, 1.0)],
        ),
        _measured(
            tmp_path / "b.csv", "B", "tflops", [("g1", 80, 1.25), ("g3", 60, 1.5)]
        ),
        _measured(
            tmp_path / "c.csv", "C", "tflops", [("g1", 200, 0.5), ("g2", 50, 2.0)]
        ),
    ]
    predictions = _predict("A", "tflops", {"g1": 90, "g2": 90, "g3": 90}) + _predict(
        "B", "tflops", {"g1": 70, "g3": 70}
    )
    sweep = "C=" + str(_swept(tmp_path / "c2.csv", [("g1", "k1", True, 250, 0.4)]))
    code, rows = _run(monkeypatch, tmp_path, predictions, measured, "--tuned", sweep)
    assert code == 0
    by_graph = {row["graph"]: row for row in rows}
    g1, g2, g3 = by_graph["g1"], by_graph["g2"], by_graph["g3"]
    assert g1["contested"] and g1["agree"] and g1["regret"] == 0
    assert g1["unmodelled"] == "C" and g1["fastest_any"] == "C"
    assert g1["unmodelled_regret"] == pytest.approx(0.5), "100 TFLOPS where C ran 200"
    assert g1["total_regret"] == 0, "among modelled engines, A untuned is the best"
    assert g1["unmodelled_total_regret"] == pytest.approx(
        0.6
    ), "100 where C tunes to 250"
    assert not g2["contested"] and g2["predicted_winner"] == "A"
    assert g2["unmodelled_regret"] == 0, "C was slower"
    assert g3["contested"] and g3["unmodelled"] == ""


def test_a_row_that_holds_no_measurement_never_wins(monkeypatch, tmp_path):
    """A 0 ms time, an `is_valid=False` row and a row bound to no metric are not
    measurements; counted, A's g1 at 0 ms would win and its regret divide by zero."""
    bound = json.dumps({"engine": "A", "metric": "time"})
    a = tmp_path / "a.csv"
    pd.DataFrame(
        [
            {
                "engine_name": "A",
                "benchmark": f"id-{graph}",
                "binding": binding,
                "is_valid": valid,
                "tflops": 1.0,
                "avgTimeMs": ms,
            }
            for graph, binding, valid, ms in (
                ("g1", bound, True, 0.0),
                ("g1", None, True, 0.05),
                ("g2", bound, True, 2.0),
                ("g3", bound, False, 0.1),
            )
        ]
    ).to_csv(a, index=False)
    b = _measured(
        tmp_path / "b.csv",
        "B",
        "time",
        [("g1", 1, 1.0), ("g2", 1, 1.0), ("g3", 1, 1.0)],
    )
    values = {"g1": 0.5, "g2": 0.5, "g3": 0.5}
    predictions = _predict("A", "time", values) + _predict(
        "B", "time", {g: 1.5 for g in values}
    )
    code, rows = _run(monkeypatch, tmp_path, predictions, [a, b])
    assert code == 0
    assert [row["graph"] for row in rows] == ["g2"], "only g2 has two measured engines"
    assert rows[0]["measured_winner"] == "B" and rows[0]["regret"] == pytest.approx(1.0)


def test_a_configuration_checked_wrong_or_infinite_is_never_the_best(
    monkeypatch, tmp_path
):
    """A wrong-but-fast configuration would otherwise be the tuned best (RFC 0019 §13.2)."""
    measured = [
        _measured(tmp_path / "a.csv", "A", "tflops", [("g1", 100, 1.0)]),
        _measured(tmp_path / "b.csv", "B", "tflops", [("g1", 80, 1.25)]),
    ]
    predictions = _predict("A", "tflops", {"g1": 90}) + _predict(
        "B", "tflops", {"g1": 70}
    )
    sweep = tmp_path / "a2.csv"
    pd.DataFrame(
        {
            "benchmark": ["id-g1"] * 3,
            "kernel": ["k1", "k2", "k3"],
            "is_valid": [True, True, True],
            "numerically_valid": [True, False, None],
            "tflops": [120.0, 999.0, float("inf")],
            "avgTimeMs": [0.8, 0.1, 0.0],
        }
    ).to_csv(sweep, index=False)
    code, rows = _run(
        monkeypatch, tmp_path, predictions, measured, "--tuned", f"A={sweep}"
    )
    assert code == 0
    assert rows[0]["config_regret"] == pytest.approx(1 - 100 / 120)


def test_an_invalid_prediction_is_no_prediction(monkeypatch, tmp_path):
    """A's NaN estimate would win `max` by position; it leaves A without a model there."""
    measured = [
        _measured(tmp_path / f"{e}.csv", e, "tflops", [("g1", t, 1.0)])
        for e, t in (("A", 100), ("B", 80), ("C", 50))
    ]
    predictions = (
        _predict("A", "tflops", {"g1": float("nan")})
        + _predict("B", "tflops", {"g1": 70})
        + _predict("C", "tflops", {"g1": 60})
    )
    code, rows = _run(monkeypatch, tmp_path, predictions, measured)
    assert code == 0
    assert rows[0]["predicted_winner"] == "B" and rows[0]["unmodelled"] == "A"


def test_corpora_of_two_kinds_of_device_are_refused(monkeypatch, tmp_path):
    """The best of two GPUs is no engine's number on either."""
    paths = []
    for engine, device in (("A", "gfx950-a"), ("B", "gfx942-b")):
        path = _measured(tmp_path / f"{engine}.csv", engine, "tflops", [("g1", 1, 1.0)])
        pd.read_csv(path).assign(device=device).to_csv(path, index=False)
        paths.append(path)
    predictions = _predict("A", "tflops", {"g1": 1}) + _predict(
        "B", "tflops", {"g1": 2}
    )
    with pytest.raises(SystemExit, match="several kinds of device"):
        _run(monkeypatch, tmp_path, predictions, paths)


def test_a_collection_without_its_metric_column_is_refused_by_name(
    monkeypatch, tmp_path
):
    path = _measured(tmp_path / "a.csv", "A", "time", [("g1", 1, 1.0)])
    pd.read_csv(path).drop(columns="avgTimeMs").to_csv(path, index=False)
    with pytest.raises(SystemExit, match=r"a\.csv: .* no avgTimeMs column"):
        _run(monkeypatch, tmp_path, _predict("A", "time", {"g1": 1}), [path])


def test_predictions_in_no_registered_metric_fail_and_say_what_was_found(
    monkeypatch, tmp_path, capsys
):
    path = _measured(tmp_path / "a.csv", "A", "tflops", [("g1", 1, 1.0)])
    code, rows = _run(monkeypatch, tmp_path, _predict("A", "TFLOPS", {"g1": 1}), [path])
    assert code == 1 and rows is None
    assert "found: TFLOPS" in capsys.readouterr().err
